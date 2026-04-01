#!/usr/bin/env python3
"""
Test script to validate the STaR setup.
Run this after installing dependencies to ensure everything works.

Usage:
    python scripts/test_setup.py
"""

import sys
import os

sys.path.append(os.getcwd())


def test_basic_imports():
    """Test that basic modules can be imported."""
    print("Testing basic imports...")

    from src.utils import extract_answer, is_equivalent, seed_everything, setup_logging
    from src.prompt_templates import apply_template, HINT_TEMPLATE, LLAMA_3_CHAT
    from src.config_parser import load_config

    print("  Basic imports: OK")
    return True


def test_ml_imports():
    """Test that ML dependencies are installed."""
    print("Testing ML imports...")

    errors = []
    warnings = []

    try:
        import torch
        print(f"  PyTorch: OK (version {torch.__version__})")
        if torch.cuda.is_available():
            print(f"  CUDA: Available ({torch.cuda.get_device_name(0)})")
        else:
            print("  CUDA: Not available (CPU only)")
    except ImportError as e:
        errors.append(f"PyTorch: {e}")

    try:
        import transformers
        print(f"  Transformers: OK (version {transformers.__version__})")
    except ImportError as e:
        errors.append(f"Transformers: {e}")

    try:
        import datasets
        print(f"  Datasets: OK (version {datasets.__version__})")
    except ImportError as e:
        errors.append(f"Datasets: {e}")

    try:
        import pandas
        print(f"  Pandas: OK (version {pandas.__version__})")
    except ImportError as e:
        errors.append(f"Pandas: {e}")

    try:
        import vllm
        print(f"  vLLM: OK (version {vllm.__version__})")
    except ImportError as e:
        errors.append(f"vLLM: {e}")
    except Exception as e:
        warnings.append(f"vLLM runtime warning: {e}")

    try:
        from unsloth import FastLanguageModel
        print("  Unsloth: OK")
    except ImportError as e:
        errors.append(f"Unsloth: {e}")
    except Exception as e:
        warnings.append(f"Unsloth runtime warning: {e}")

    try:
        from trl import SFTTrainer
        print("  TRL: OK")
    except ImportError as e:
        errors.append(f"TRL: {e}")
    except Exception as e:
        warnings.append(f"TRL runtime warning: {e}")

    if errors:
        print("\n  Missing dependencies:")
        for err in errors:
            print(f"    - {err}")
        if warnings:
            print("\n  Optional/runtime warnings:")
            for warning in warnings:
                print(f"    - {warning}")
        return False

    if warnings:
        print("\n  Optional/runtime warnings:")
        for warning in warnings:
            print(f"    - {warning}")

    return True


def test_extract_answer():
    """Test the answer extraction function."""
    print("Testing extract_answer...")

    from src.utils import extract_answer

    tests = [
        ("The answer is #### 42", "42"),
        ("\\boxed{123}", "123"),
        ("The result is 3.14", "3.14"),
        ("Some text with numbers 10, 20, 30", "30"),
        ("#### -5", "-5"),
        ("No numbers here", None),
    ]

    for text, expected in tests:
        result = extract_answer(text)
        if result != expected:
            print(f"  FAIL: extract_answer('{text}') = '{result}', expected '{expected}'")
            return False

    print("  extract_answer: OK")
    return True


def test_is_equivalent():
    """Test the answer equivalence function."""
    print("Testing is_equivalent...")

    from src.utils import is_equivalent

    tests = [
        ("42", "42", True),
        ("42.0", "42", True),
        ("42.000001", "42", True),
        (None, "42", False),
        ("42", None, False),
        ("100", "42", False),
    ]

    for pred, gt, expected in tests:
        result = is_equivalent(pred, gt)
        if result != expected:
            print(f"  FAIL: is_equivalent('{pred}', '{gt}') = {result}, expected {expected}")
            return False

    print("  is_equivalent: OK")
    return True


def test_prompt_template():
    """Test the prompt template."""
    print("Testing prompt template...")

    from src.prompt_templates import apply_template

    template = apply_template("What is 2+2?")

    if "<|start_header_id|>user<|end_header_id|>" not in template:
        print("  FAIL: Missing user header")
        return False

    if "What is 2+2?" not in template:
        print("  FAIL: Question not in template")
        return False

    if "<|start_header_id|>assistant<|end_header_id|>" not in template:
        print("  FAIL: Missing assistant header")
        return False

    print("  prompt template: OK")
    return True


def test_config():
    """Test config loading."""
    print("Testing config...")

    from src.config_parser import load_config

    config = load_config("configs/config.yaml")

    required_keys = ['project', 'model', 'generation', 'training']
    for key in required_keys:
        if key not in config:
            print(f"  FAIL: Missing key '{key}' in config")
            return False

    print("  config: OK")
    return True


def test_dataset():
    """Test dataset loading (requires internet)."""
    print("Testing dataset loading (this may take a moment)...")

    try:
        from src.dataset import GSM8KDataset
        ds = GSM8KDataset(split="test")
        data = ds.get_data()

        if len(data) == 0:
            print("  WARNING: Dataset is empty")
            return False

        # Check first item has required keys
        required_keys = ['question', 'gold_reasoning', 'ground_truth']
        for key in required_keys:
            if key not in data[0]:
                print(f"  WARNING: Missing key '{key}' in dataset item")
                return False

        print(f"  dataset: OK ({len(data)} test examples)")
        return True

    except Exception as e:
        print(f"  WARNING: Optional dataset check failed: {e}")
        return False


def test_directories():
    """Test that required directories exist."""
    print("Testing directories...")

    dirs = ['data/raw', 'data/processed', 'data/checkpoints', 'logs']
    missing = []

    for d in dirs:
        if not os.path.exists(d):
            missing.append(d)

    if missing:
        print(f"  Missing directories: {missing}")
        print("  Creating them...")
        for d in missing:
            os.makedirs(d, exist_ok=True)

    print("  directories: OK")
    return True


def main():
    print("=" * 50)
    print("STaR Setup Validation")
    print("=" * 50)
    print()

    all_passed = True

    # Basic tests (no ML dependencies)
    tests = [
        test_directories,
        test_basic_imports,
        test_extract_answer,
        test_is_equivalent,
        test_prompt_template,
        test_config,
    ]

    for test in tests:
        try:
            if not test():
                all_passed = False
        except Exception as e:
            print(f"  ERROR: {e}")
            all_passed = False
        print()

    # ML dependency tests
    print("=" * 50)
    print("ML Dependencies")
    print("=" * 50)
    print()

    if not test_ml_imports():
        all_passed = False
        print("\n  Run 'pip install -r requirements.txt' to install missing dependencies")
    print()

    # Dataset test (optional, requires internet)
    print("=" * 50)
    print("Dataset Test (requires internet)")
    print("=" * 50)
    print()

    try:
        test_dataset()
    except Exception as e:
        print(f"  Skipped: {e}")
    print()

    # Summary
    print("=" * 50)
    if all_passed:
        print("All tests passed! Ready to run experiments.")
        print()
        print("Next steps:")
        print("  1. ./run.sh eval-base    # Get baseline accuracy")
        print("  2. ./run.sh run          # Run STaR training")
        print("  3. ./run.sh eval         # Evaluate all iterations")
    else:
        print("Some tests failed. Please fix the issues above.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
