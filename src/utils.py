import os
import random
import re
import logging
import math
import torch
import numpy as np
from typing import Optional, Any


def seed_everything(seed: int):
    """Sets seed for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(name: str) -> logging.Logger:
    """Configures console logging."""
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        level=logging.INFO,
    )
    return logging.getLogger(name)


def extract_answer(text: str) -> Optional[str]:
    """
    Robust regex extraction for Math/GSM8K.
    Handles LaTeX boxing, #### markers, and fallback numbers.
    """
    if not text:
        return None

    # Priority 1: LaTeX Boxed \boxed{123}
    match = re.search(r"\\boxed\{([^}]+)\}", text)
    if match:
        return match.group(1).strip()

    # Priority 2: GSM8K #### delimiter
    match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if match:
        return match.group(1).replace(",", "").strip()

    # Priority 3: Last number fallback (Risky, but increases recall)
    # We look for a number at the end of the text
    numbers = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if numbers:
        return numbers[-1].replace(",", "").strip()

    return None


def normalize_answer_value(value: Any) -> Optional[str]:
    """Normalize answer values read from models, pandas, or config artifacts."""
    if value is None:
        return None

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        if math.isnan(value) or math.isinf(value):
            return None
        if float(value).is_integer():
            return str(int(value))
        return format(float(value), ".15g")

    normalized = str(value).strip()
    if not normalized:
        return None
    return normalized.replace(",", "")


def is_equivalent(pred: Any, gt: Any) -> bool:
    """Compares answers with float tolerance after normalizing common dtypes."""
    pred_normalized = normalize_answer_value(pred)
    gt_normalized = normalize_answer_value(gt)
    if pred_normalized is None or gt_normalized is None:
        return False
    try:
        return abs(float(pred_normalized) - float(gt_normalized)) < 1e-6
    except ValueError:
        return pred_normalized == gt_normalized
