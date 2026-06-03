#!/usr/bin/env python
import copy
import os
import sys

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from configs.config import Config, load_sampling_configs
from modules.model import ELF_models
from modules.t5_encoder import get_encoder
from transformers import AutoTokenizer
from utils.checkpoint_utils import load_checkpoint
from utils.data_utils import get_dataloader, get_pad_token_id, load_dataset_split
from utils.encoder_utils import encode_text
from utils.generation_utils import (
    _dlm_decode_batch,
    _generate_samples_single_batch,
    mask_after_eos,
    shift_left,
)
from utils.sampling_utils import get_sampling_steps
from utils.train_utils import TrainState, get_optimizer, unwrap_model


def main():
    with open(os.path.join(REPO_ROOT, "outputs/elf_b-mcmd-python/config.yml")) as f:
        cfg_dict = yaml.safe_load(f)
    config = Config()
    for key, value in cfg_dict.items():
        if hasattr(config, key) and key != "sampling_configs":
            setattr(config, key, value)
    config.sampling_configs = load_sampling_configs(config.sampling_configs_path)
    sampling_config = config.sampling_configs[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("max_length:", config.max_length, "max_input_length:", config.max_input_length)
    print("gen_length:", config.max_length - config.max_input_length)

    tokenizer = AutoTokenizer.from_pretrained(config.encoder_model_name)
    pad_token_id = get_pad_token_id(tokenizer, config.pad_token)
    eos_token_id = tokenizer.eos_token_id
    print("pad_token_id:", pad_token_id, "eos_token_id:", eos_token_id)

    eval_dataset = load_dataset_split(config.eval_data_path)
    dataloader = get_dataloader(
        eval_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        max_seq_length=config.max_length,
        pad_token_id=pad_token_id,
        max_input_seq_length=config.max_input_length,
        distributed=False,
    )

    _, encoder = get_encoder(config.encoder_model_name, torch.float32)
    encoder = encoder.to(device).eval()
    for param in encoder.parameters():
        param.requires_grad_(False)

    model = ELF_models[config.model](
        text_encoder_dim=512,
        max_length=config.max_length,
        num_time_tokens=config.num_time_tokens,
        num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens,
        vocab_size=len(tokenizer),
        num_model_mode_tokens=config.num_model_mode_tokens,
        bottleneck_dim=config.bottleneck_dim,
    ).to(device)

    optimizer = get_optimizer(model, config, lr=1e-4)
    generator = torch.Generator(device=device).manual_seed(42)
    state = TrainState(
        model=model,
        optimizer=optimizer,
        lr_scheduler=None,
        ema_params1=TrainState.init_ema(model),
        step=11710,
        epoch=5,
        dropout_generator=generator,
    )
    state, _ = load_checkpoint(os.path.join(REPO_ROOT, "outputs/elf_b-mcmd-python/checkpoint_11710"), state)
    eval_model = copy.deepcopy(unwrap_model(model))
    eval_model.load_state_dict(state.ema_params1)
    eval_model.eval()
    model = eval_model

    batch = next(iter(dataloader))
    input_ids = torch.from_numpy(np.array(batch["input_ids"])).to(device).long()
    encoder_attention_mask = torch.from_numpy(np.array(batch["encoder_attention_mask"])).to(device).float()
    cond_seq_mask_arr = torch.from_numpy(np.array(batch["cond_seq_mask"])).to(device).float()

    print("\n=== dataset / batch sample 0 ===")
    print("target:", batch["target"][0][:160])
    print("diff head:", batch["input"][0][:160].replace("\n", "\\n"))

    cond_seq = encode_text(
        input_ids,
        encoder_attention_mask,
        encoder,
        config.latent_mean,
        config.latent_std,
    ).to(next(model.parameters()).dtype)
    batch_size = input_ids.shape[0]
    d_model = cond_seq.shape[-1]
    z = (
        torch.randn(
            (batch_size, config.max_length, d_model),
            generator=generator,
            dtype=next(model.parameters()).dtype,
            device=device,
        )
        * config.denoiser_noise_scale
    )

    num_sampling_steps = sampling_config.num_sampling_steps[0]
    cfg_scale = sampling_config.cfgs[0]
    self_cond_cfg_scale = sampling_config.self_cond_cfg_scales[0]
    t_steps = get_sampling_steps(
        num_sampling_steps,
        sampling_config.time_schedule,
        config.denoiser_p_mean,
        config.denoiser_p_std,
        device,
        next(model.parameters()).dtype,
    )

    with torch.no_grad():
        latent = _generate_samples_single_batch(
            model=model,
            generator=generator,
            z=z,
            t_steps=t_steps,
            cond_seq=cond_seq,
            cond_seq_mask=cond_seq_mask_arr,
            config=config,
            sampling_config=sampling_config,
            cfg_scale=cfg_scale,
            self_cond_cfg_scale=self_cond_cfg_scale,
        )
        predicted_ids = _dlm_decode_batch(
            latent,
            model,
            t_steps[-1].item(),
            config,
            self_cond_cfg_scale,
        )
        cond_len = cond_seq_mask_arr.to(torch.int32).sum(dim=1)
        gen_length = config.max_length - config.max_input_length
        predicted_ids = shift_left(predicted_ids, cond_len, 0)[:, :gen_length]
        raw = predicted_ids[0].detach().cpu().tolist()
        masked = mask_after_eos(predicted_ids, eos_token_id, pad_token_id)[0].detach().cpu().tolist()

    print("cond_len:", int(cond_len[0]), "gen_length:", gen_length)
    print("raw predicted ids (first 20):", raw[:20])
    print("unique ids:", sorted(set(raw)))
    print("count token 1 (eos/pad):", raw.count(1), "/", len(raw))
    print("decode raw skip_special:", repr(tokenizer.decode(raw, skip_special_tokens=True)))
    print("decode masked skip_special:", repr(tokenizer.decode(masked, skip_special_tokens=True)))


if __name__ == "__main__":
    main()
