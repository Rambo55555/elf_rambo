"""SwanLab experiment tracking helpers."""

from typing import Any, Dict, Optional

from utils.logging_utils import log_for_0

try:
    import swanlab
except ImportError:
    swanlab = None  # type: ignore

_RUN = None


def is_available() -> bool:
    return swanlab is not None


def is_enabled(config) -> bool:
    return bool(getattr(config, "use_swanlab", False)) and is_available()


def init(config, rank: int = 0) -> None:
    """Initialize a SwanLab run on rank 0."""
    global _RUN
    if not is_enabled(config) or rank != 0:
        return

    tags = config.swanlab_tag.split(",") if getattr(config, "swanlab_tag", None) else None
    config_dict = {k: getattr(config, k) for k in dir(config) if not k.startswith("_")}
    _RUN = swanlab.init(
        project=config.swanlab_project,
        workspace=getattr(config, "swanlab_workspace", None),
        experiment_name=config.swanlab_run_name,
        tags=tags,
        config=config_dict,
        id=config.swanlab_run_name,
        resume=getattr(config, "swanlab_resume", "allow"),
        logdir="/tmp/swanlab",
    )
    run_url = getattr(_RUN, "public_url", None) or getattr(_RUN, "url", None)
    resume_suffix = f" (resume={config.swanlab_resume}, id={config.swanlab_run_name})"
    log_for_0(f"SwanLab initialized: {run_url}{resume_suffix}")


def log(metrics: Dict[str, Any], step: Optional[int] = None) -> None:
    if not is_available() or _RUN is None:
        return
    try:
        swanlab.log(metrics, step=step)
    except Exception as e:
        log_for_0(f"Warning: swanlab.log failed: {e}")


def make_text(text: str):
    if not is_available():
        return text
    return swanlab.Text(text)


def format_cond_samples(samples) -> str:
    """Format conditional generation samples as markdown text."""
    blocks = []
    for tid, orig, gen, ctx in samples:
        blocks.append(
            f"### Sample {tid}\n\n"
            f"**Context:**\n{ctx}\n\n"
            f"**Reference:**\n{orig}\n\n"
            f"**Generated:**\n{gen}"
        )
    return "\n\n---\n\n".join(blocks)


def format_uncond_samples(samples) -> str:
    blocks = []
    for tid, gen in samples:
        blocks.append(f"### Sample {tid}\n\n{gen}")
    return "\n\n---\n\n".join(blocks)


def finish() -> None:
    global _RUN
    if not is_available():
        return
    try:
        swanlab.finish()
    except Exception as e:
        log_for_0(f"Warning: swanlab.finish failed: {e}")
    _RUN = None
