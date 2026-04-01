import yaml
import argparse
from typing import Dict, Any


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a top-level mapping.")

    # Set defaults for training options
    if "training" not in config:
        config["training"] = {}
    config["training"].setdefault("use_wandb", True)
    config["training"].setdefault("save_checkpoints", True)
    config["training"].setdefault("save_freq", 1)
    config["training"].setdefault("save_total_limit", 3)
    config["training"].setdefault("logging_steps", 10)
    config["training"].setdefault("warmup_ratio", 0.03)

    # Set defaults for filtering options
    if "filtering" not in config:
        config["filtering"] = {}
    config["filtering"].setdefault("skip_solved", True)
    config["filtering"].setdefault("min_trace_length", 50)

    if "generation" not in config:
        config["generation"] = {}
    config["generation"].setdefault("batch_size", 128)
    config["generation"].setdefault("rationalization", True)

    validate_config(config)
    return config


def _require_section(config: Dict[str, Any], section: str) -> Dict[str, Any]:
    value = config.get(section)
    if not isinstance(value, dict):
        raise ValueError(f"Missing or invalid '{section}' section in config.")
    return value


def _require_positive_int(section: Dict[str, Any], key: str, location: str) -> None:
    value = section.get(key)
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"'{location}.{key}' must be a positive integer.")


def _require_non_negative_int(section: Dict[str, Any], key: str, location: str) -> None:
    value = section.get(key)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"'{location}.{key}' must be a non-negative integer.")


def _require_bool(section: Dict[str, Any], key: str, location: str) -> None:
    value = section.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"'{location}.{key}' must be a boolean.")


def validate_config(config: Dict[str, Any]) -> None:
    project = _require_section(config, "project")
    model = _require_section(config, "model")
    generation = _require_section(config, "generation")
    filtering = _require_section(config, "filtering")
    training = _require_section(config, "training")

    for key in ("name", "output_dir", "checkpoint_dir"):
        value = project.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"'project.{key}' must be a non-empty string.")

    _require_non_negative_int(project, "seed", "project")
    _require_positive_int(project, "num_iterations", "project")

    if not isinstance(model.get("base_model"), str) or not model["base_model"].strip():
        raise ValueError("'model.base_model' must be a non-empty string.")
    _require_positive_int(model, "max_seq_length", "model")
    _require_bool(model, "load_in_4bit", "model")

    _require_positive_int(generation, "num_samples", "generation")
    _require_positive_int(generation, "batch_size", "generation")
    if float(generation.get("temperature", 0.0)) < 0:
        raise ValueError("'generation.temperature' must be non-negative.")
    top_p = float(generation.get("top_p", 0.0))
    if not 0 < top_p <= 1:
        raise ValueError("'generation.top_p' must be in the range (0, 1].")
    _require_bool(generation, "rationalization", "generation")

    _require_non_negative_int(filtering, "min_trace_length", "filtering")
    _require_bool(filtering, "skip_solved", "filtering")

    _require_positive_int(training, "batch_size", "training")
    _require_positive_int(training, "grad_accumulation", "training")
    if float(training.get("learning_rate", 0.0)) <= 0:
        raise ValueError("'training.learning_rate' must be positive.")
    if float(training.get("epochs", 0.0)) <= 0:
        raise ValueError("'training.epochs' must be positive.")
    _require_positive_int(training, "lora_r", "training")
    _require_positive_int(training, "lora_alpha", "training")
    if float(training.get("lora_dropout", -1.0)) < 0:
        raise ValueError("'training.lora_dropout' must be non-negative.")
    if float(training.get("warmup_ratio", 0.0)) < 0 or float(
        training.get("warmup_ratio", 0.0)
    ) > 1:
        raise ValueError("'training.warmup_ratio' must be in the range [0, 1].")
    _require_positive_int(training, "logging_steps", "training")
    _require_bool(training, "use_wandb", "training")
    _require_bool(training, "save_checkpoints", "training")
    _require_positive_int(training, "save_freq", "training")
    _require_non_negative_int(training, "save_total_limit", "training")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--iter", type=int, default=0)
    # Modes: 'standard' (Generate new data) or 'rationalize' (Fix bad data)
    parser.add_argument(
        "--mode", type=str, default="standard", choices=["standard", "rationalize"]
    )
    return parser.parse_args()
