#!/usr/bin/env python
"""Convert MCMD commit-message JSONL files to ELF conditional training format.

Source format (one JSON object per line):
    {"repo": "...", "sha": "...", "time": "...", "msg": "...", "diff": "..."}

ELF format (HuggingFace `save_to_disk`, same schema as xsum/wmt T5 datasets):
    input                  <- diff  (condition text)
    target                 <- msg   (generation target)
    index
    condition_input_ids    <- T5 token ids of diff
    condition_sequence_length
    input_ids              <- T5 token ids of msg
    sequence_length

Example:
    python scripts/convert_mcmd_to_elf.py \\
        --input_dir /data/DataLACP/rambo/data/MCMD-New/python \\
        --output_dir dataset/mcmd_python
"""

from __future__ import annotations

import argparse
import json
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import sys
from pathlib import Path

from datasets import Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = "/data/DataLACP/rambo/data/MCMD-New/python"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "dataset" / "mcmd_python"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert MCMD JSONL to ELF dataset format.")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing train.jsonl and test.jsonl.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Root output directory; writes train/ and test/ subdirectories.",
    )
    parser.add_argument(
        "--encoder_model_name",
        type=str,
        default="t5-small",
        help="Tokenizer used for condition_input_ids and input_ids (matches training config).",
    )
    parser.add_argument(
        "--input_key",
        type=str,
        default="diff",
        help="JSONL field used as ELF condition input.",
    )
    parser.add_argument(
        "--target_key",
        type=str,
        default="msg",
        help="JSONL field used as ELF generation target.",
    )
    parser.add_argument(
        "--hf_endpoint",
        type=str,
        default=os.environ.get("HF_ENDPOINT"),
        help="Optional HuggingFace mirror endpoint (e.g. https://hf-mirror.com).",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize_target(tokenizer, text: str) -> list[int]:
    """Tokenize generation target and append EOS, matching official ELF T5 datasets."""
    target_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not target_ids or target_ids[-1] != eos_id):
        target_ids = target_ids + [eos_id]
    return target_ids


def convert_split(
    rows: list[dict],
    tokenizer,
    input_key: str,
    target_key: str,
) -> Dataset:
    examples = []
    for index, row in enumerate(tqdm(rows, desc="tokenizing")):
        source = row[input_key]
        target = row[target_key]
        condition_input_ids = tokenizer(source, add_special_tokens=False)["input_ids"]
        input_ids = tokenize_target(tokenizer, target)
        examples.append(
            {
                "input": source,
                "target": target,
                "index": index,
                "condition_input_ids": condition_input_ids,
                "condition_sequence_length": len(condition_input_ids),
                "input_ids": input_ids,
                "sequence_length": len(input_ids),
            }
        )
    return Dataset.from_list(examples)


def main() -> None:
    args = parse_args()
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    splits = {
        "train": input_dir / "train.jsonl",
        "test": input_dir / "test.jsonl",
    }

    for split, path in splits.items():
        if not path.is_file():
            print(f"Missing {path}", file=sys.stderr)
            sys.exit(1)

    print(f"Loading tokenizer: {args.encoder_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_model_name)

    for split, path in splits.items():
        print(f"Converting {path} ...")
        rows = load_jsonl(path)
        dataset = convert_split(rows, tokenizer, args.input_key, args.target_key)
        split_out = output_dir / split
        split_out.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(split_out))
        print(f"Saved {len(dataset)} examples to {split_out}")


if __name__ == "__main__":
    main()
