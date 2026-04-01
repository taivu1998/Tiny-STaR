import sys
import os
import json
import pandas as pd
from vllm import LLM, SamplingParams
from tqdm import tqdm

sys.path.append(os.getcwd())
from src.config_parser import load_config
from src.dataset import GSM8KDataset
from src.prompt_templates import apply_template
from src.utils import extract_answer, is_equivalent, setup_logging, seed_everything

logger = setup_logging("Eval")


def evaluate_model(model_path: str, config: dict, split: str = "test") -> dict:
    """
    Evaluate a model on GSM8K test set.
    Returns accuracy metrics.
    """
    logger.info(f"Evaluating model: {model_path}")

    # Load test data
    ds = GSM8KDataset(split=split)
    data = ds.get_data()

    # Prepare prompts
    prompts = [apply_template(item["question"]) for item in data]
    ground_truths = [item["ground_truth"] for item in data]

    # Load model
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        trust_remote_code=True,
        max_model_len=config["model"]["max_seq_length"],
        dtype="auto",
        gpu_memory_utilization=0.90,
    )

    # Use greedy decoding for evaluation (Pass@1)
    sampling_params = SamplingParams(
        temperature=0.0, top_p=1.0, max_tokens=1024, n=1, stop=["<|eot_id|>"]
    )

    # Generate
    logger.info(f"Generating {len(prompts)} completions...")
    outputs = llm.generate(prompts, sampling_params)

    # Evaluate
    correct = 0
    results = []

    for i, (out, gt) in enumerate(zip(outputs, ground_truths)):
        generated = out.outputs[0].text
        extracted = extract_answer(generated)
        is_correct = is_equivalent(extracted, gt)

        if is_correct:
            correct += 1

        results.append(
            {
                "question": data[i]["question"],
                "ground_truth": gt,
                "generated": generated,
                "extracted": extracted,
                "correct": is_correct,
            }
        )

    accuracy = correct / len(data) * 100

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": len(data),
        "results": results,
    }


def get_model_path_for_iteration(config: dict, iteration: int) -> str:
    """
    Get model path for a given iteration.

    Iteration mapping:
    - 0 = baseline (original base model, no training)
    - 1 = iter_0_merged (after 1st training loop)
    - 2 = iter_1_merged (after 2nd training loop)
    - etc.
    """
    if iteration == 0:
        return config["model"]["base_model"]
    else:
        return os.path.join(
            config["project"]["checkpoint_dir"], f"iter_{iteration - 1}_merged"
        )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate STaR models on GSM8K")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument(
        "--model", type=str, default=None, help="Specific model path to evaluate"
    )
    parser.add_argument(
        "--iter",
        type=int,
        default=None,
        help="Evaluate specific iteration: 0=baseline (no training), 1=after 1st training, 2=after 2nd training, etc.",
    )
    parser.add_argument(
        "--all", action="store_true", help="Evaluate all iterations including baseline"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./eval_results.json",
        help="Output file for results",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(config["project"]["seed"])

    all_results = {}

    if args.model:
        # Evaluate specific model
        result = evaluate_model(args.model, config)
        logger.info(
            f"Accuracy: {result['accuracy']:.2f}% ({result['correct']}/{result['total']})"
        )
        all_results["custom"] = {
            "model": args.model,
            "accuracy": result["accuracy"],
            "correct": result["correct"],
            "total": result["total"],
        }

    elif args.iter is not None:
        # Evaluate specific iteration
        # Use helper function for clarity
        model_path = get_model_path_for_iteration(config, args.iter)

        result = evaluate_model(model_path, config)

        # Use clearer naming: "baseline" for iter 0, "iter_N" for others
        if args.iter == 0:
            label = "baseline"
        else:
            label = f"iter_{args.iter}"

        logger.info(f"{label} Accuracy: {result['accuracy']:.2f}%")
        all_results[label] = {
            "model": model_path,
            "accuracy": result["accuracy"],
            "correct": result["correct"],
            "total": result["total"],
        }

    elif args.all:
        # Evaluate baseline and all iterations
        num_iters = config["project"]["num_iterations"]

        # Baseline (before any training) - labeled as "baseline"
        logger.info("=== Evaluating Baseline ===")
        baseline_result = evaluate_model(config["model"]["base_model"], config)
        logger.info(f"Baseline Accuracy: {baseline_result['accuracy']:.2f}%")
        all_results["baseline"] = {
            "model": config["model"]["base_model"],
            "accuracy": baseline_result["accuracy"],
            "correct": baseline_result["correct"],
            "total": baseline_result["total"],
        }

        # Each iteration
        # Training saves: iter_0_merged, iter_1_merged, ... (for iterations 0, 1, 2, ...)
        # Label as: iter_1, iter_2, iter_3, ... to represent "after 1st, 2nd, 3rd training"
        for i in range(num_iters):
            checkpoint_path = os.path.join(
                config["project"]["checkpoint_dir"], f"iter_{i}_merged"
            )

            if os.path.exists(checkpoint_path):
                logger.info(
                    f"=== Evaluating Iteration {i + 1} (checkpoint: iter_{i}_merged) ==="
                )
                result = evaluate_model(checkpoint_path, config)
                logger.info(f"Iteration {i + 1} Accuracy: {result['accuracy']:.2f}%")
                all_results[f"iter_{i + 1}"] = {
                    "model": checkpoint_path,
                    "accuracy": result["accuracy"],
                    "correct": result["correct"],
                    "total": result["total"],
                }
            else:
                logger.warning(f"Checkpoint not found: {checkpoint_path}")

        # Print summary
        print("\n" + "=" * 50)
        print("EVALUATION SUMMARY")
        print("=" * 50)
        for name, data in all_results.items():
            print(
                f"{name:15} | Accuracy: {data['accuracy']:6.2f}% | {data['correct']}/{data['total']}"
            )
        print("=" * 50)

    else:
        parser.print_help()
        return

    # Save results
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
