import math
from typing import Dict, Any


def resolve_save_configuration(
    dataset_size: int,
    per_device_batch_size: int,
    grad_accumulation: int,
    save_checkpoints: bool,
    save_freq: int,
    save_total_limit: int,
) -> Dict[str, Any]:
    """Translate repo-level checkpoint settings into TrainingArguments values."""
    if not save_checkpoints:
        return {"save_strategy": "no", "save_total_limit": 0}

    if save_freq <= 1:
        return {"save_strategy": "epoch", "save_total_limit": save_total_limit}

    effective_micro_batch = max(1, per_device_batch_size * grad_accumulation)
    steps_per_epoch = max(1, math.ceil(dataset_size / effective_micro_batch))
    return {
        "save_strategy": "steps",
        "save_steps": steps_per_epoch * save_freq,
        "save_total_limit": save_total_limit,
    }
