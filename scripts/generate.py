import sys
import os
import pandas as pd
from vllm import LLM, SamplingParams

sys.path.append(os.getcwd())
from src.config_parser import load_config, parse_args
from src.dataset import GSM8KDataset
from src.prompt_templates import apply_template, apply_rationalize_template
from src.utils import seed_everything, setup_logging

logger = setup_logging("Generate")


def get_solved_questions(buffer_path: str) -> set:
    """Get set of questions already solved in replay buffer."""
    if not os.path.exists(buffer_path):
        return set()
    try:
        df = pd.read_json(buffer_path, lines=True)
        return set(df["question"].unique()) if not df.empty else set()
    except Exception:
        return set()


def batched(items, batch_size: int):
    """Yield fixed-size slices while preserving item order."""
    for start in range(0, len(items), batch_size):
        yield start, items[start : start + batch_size]


def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config["project"]["seed"])

    logger.info(f"--- Generation Mode: {args.mode} | Iteration: {args.iter} ---")

    # 1. Prepare Prompts
    prompts = []
    metadata = []

    if args.mode == "standard":
        # Load fresh GSM8K questions
        ds = GSM8KDataset()
        data = ds.get_data()

        # Get config option for skipping solved questions
        skip_solved = config.get("filtering", {}).get("skip_solved", True)

        # Optionally skip already solved questions from replay buffer
        solved_questions = set()
        if skip_solved:
            buffer_path = os.path.join(
                config["project"]["output_dir"], "replay_buffer.jsonl"
            )
            solved_questions = get_solved_questions(buffer_path)
            if solved_questions:
                logger.info(
                    f"Skipping {len(solved_questions)} already solved questions"
                )

        for item in data:
            # Skip if already solved and skip_solved is enabled
            if skip_solved and item["question"] in solved_questions:
                continue
            prompts.append(apply_template(item["question"]))
            metadata.append(item)

    elif args.mode == "rationalize":
        # Load failures from the previous Filter step
        fail_path = os.path.join(
            config["project"]["output_dir"], f"iter_{args.iter}_incorrect.jsonl"
        )
        if not os.path.exists(fail_path):
            logger.warning("No incorrect traces found. Skipping rationalization.")
            return

        df = pd.read_json(fail_path, lines=True)
        if df.empty:
            logger.warning("Incorrect file is empty. Skipping rationalization.")
            return

        for _, row in df.iterrows():
            # Apply rationalization template - properly wraps hint-injected question
            prompts.append(
                apply_rationalize_template(row["question"], row["ground_truth"])
            )
            metadata.append(
                {"question": row["question"], "ground_truth": row["ground_truth"]}
            )

    # Check if we have any prompts to process
    if not prompts:
        logger.warning("No prompts to process. Exiting.")
        return

    logger.info(f"Prepared {len(prompts)} prompts for generation")

    # 2. Load Model (Base or Merged)
    model_path = config["model"]["base_model"]
    if args.iter > 0:
        # Load the merged model from the previous iteration
        prev_path = os.path.join(
            config["project"]["checkpoint_dir"], f"iter_{args.iter - 1}_merged"
        )
        if os.path.exists(prev_path):
            model_path = prev_path

    logger.info(f"Loading Model: {model_path}")
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        trust_remote_code=True,
        max_model_len=config["model"]["max_seq_length"],
        dtype="auto",
        gpu_memory_utilization=0.90,  # Leave some headroom
    )

    sampling_params = SamplingParams(
        temperature=config["generation"]["temperature"],
        top_p=config["generation"]["top_p"],
        max_tokens=1024,
        n=config["generation"]["num_samples"],
        stop=["<|eot_id|>"],
    )

    results = []
    batch_size = max(1, int(config["generation"].get("batch_size", len(prompts))))
    logger.info(f"Using generation batch size: {batch_size}")

    # 3. Execute in explicit batches so config.batch_size affects runtime behavior.
    for batch_start, batch_prompts in batched(prompts, batch_size):
        batch_metadata = metadata[batch_start : batch_start + len(batch_prompts)]
        batch_index = batch_start // batch_size + 1
        total_batches = (len(prompts) + batch_size - 1) // batch_size
        logger.info(
            "Generating batch %d/%d (%d prompts)",
            batch_index,
            total_batches,
            len(batch_prompts),
        )
        outputs = llm.generate(batch_prompts, sampling_params)

        # 4. Save Raw Outputs
        for i, out in enumerate(outputs):
            meta = batch_metadata[i]
            for sample_index, sample in enumerate(out.outputs):
                results.append(
                    {
                        "question": meta["question"],
                        "generated_text": sample.text,
                        "ground_truth": meta.get("ground_truth"),
                        "iteration": args.iter,
                        "mode": args.mode,
                        "sample_index": sample_index,
                    }
                )

    filename = f"iter_{args.iter}_{args.mode}.jsonl"
    out_path = os.path.join(config["project"]["output_dir"], filename)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    pd.DataFrame(results).to_json(out_path, orient="records", lines=True)
    logger.info(f"Saved {len(results)} raw traces to {out_path}")


if __name__ == "__main__":
    main()
