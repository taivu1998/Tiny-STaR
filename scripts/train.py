import sys
import os
import torch
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from transformers import TrainingArguments
from datasets import load_dataset
from unsloth import FastLanguageModel

sys.path.append(os.getcwd())
from src.config_parser import load_config, parse_args
from src.prompt_templates import apply_template, get_response_template
from src.training_utils import resolve_save_configuration
from src.utils import seed_everything, setup_logging

logger = setup_logging("Train")


def load_model_for_training(config: dict, iteration: int):
    """
    Load model for training. For iter > 0, loads from previous merged weights.
    """
    # Determine which model to load
    if iteration > 0:
        prev_path = os.path.join(
            config["project"]["checkpoint_dir"], f"iter_{iteration - 1}_merged"
        )
        if os.path.exists(prev_path):
            model_name = prev_path
            logger.info(f"Loading from previous iteration: {prev_path}")
        else:
            logger.warning(
                f"Previous checkpoint not found at {prev_path}, using base model"
            )
            model_name = config["model"]["base_model"]
    else:
        model_name = config["model"]["base_model"]
        logger.info(f"Loading base model: {model_name}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=config["model"]["max_seq_length"],
        dtype=None,
        load_in_4bit=config["model"]["load_in_4bit"],
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=config["training"]["lora_r"],
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=config["training"]["lora_alpha"],
        lora_dropout=config["training"]["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config["project"]["seed"],
    )

    return model, tokenizer


def formatting_func_for_training(examples, tokenizer):
    """
    Format function for SFTTrainer.
    Formats question-answer pairs into the chat template.
    """
    texts = []
    for q, a in zip(examples["question"], examples["answer"]):
        text = apply_template(instruction=q, response=a) + tokenizer.eos_token
        texts.append(text)
    return texts


def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config["project"]["seed"])

    logger.info(f"=== Training Iteration {args.iter} ===")

    # 1. Load Data (Replay Buffer)
    buffer_path = os.path.join(config["project"]["output_dir"], "replay_buffer.jsonl")
    if not os.path.exists(buffer_path):
        logger.error("No buffer found. Run generation and filtering first.")
        return

    dataset = load_dataset("json", data_files=buffer_path, split="train")
    logger.info(f"Loaded {len(dataset)} training examples from buffer")

    if len(dataset) == 0:
        logger.error("Buffer is empty. No training data available.")
        return

    # 2. Load Model (handles iteration-based loading)
    model, tokenizer = load_model_for_training(config, args.iter)

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Masking - train only on assistant response
    # Use get_response_template() to ensure exact match with prompt template
    response_template = get_response_template()
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template, tokenizer=tokenizer
    )

    # 4. Train
    out_dir = os.path.join(
        config["project"]["checkpoint_dir"], f"iter_{args.iter}_lora"
    )
    os.makedirs(out_dir, exist_ok=True)

    # Get warmup ratio from config, default to 0.03
    warmup_ratio = config["training"].get("warmup_ratio", 0.03)

    # Get config options for wandb and checkpoint saving
    use_wandb = config["training"].get("use_wandb", True)
    save_checkpoints = config["training"].get("save_checkpoints", True)
    save_freq = config["training"].get("save_freq", 1)

    # Configure reporting
    report_to = "wandb" if use_wandb else "none"

    save_total_limit = config["training"].get("save_total_limit", 3)
    save_config = resolve_save_configuration(
        dataset_size=len(dataset),
        per_device_batch_size=config["training"]["batch_size"],
        grad_accumulation=config["training"]["grad_accumulation"],
        save_checkpoints=save_checkpoints,
        save_freq=save_freq,
        save_total_limit=save_total_limit,
    )
    logger.info(
        "Checkpoint saving strategy: %s%s",
        save_config["save_strategy"],
        (
            f" (every {save_freq} epoch(s), {save_config['save_steps']} steps)"
            if save_config["save_strategy"] == "steps"
            else ""
        ),
    )

    training_args_kwargs = dict(
        output_dir=out_dir,
        per_device_train_batch_size=config["training"]["batch_size"],
        gradient_accumulation_steps=config["training"]["grad_accumulation"],
        learning_rate=float(config["training"]["learning_rate"]),
        num_train_epochs=config["training"]["epochs"],
        warmup_ratio=warmup_ratio,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",
        logging_steps=config["training"].get("logging_steps", 10),
        save_strategy=save_config["save_strategy"],
        save_total_limit=save_config["save_total_limit"],
        report_to=report_to,
        seed=config["project"]["seed"],
    )
    if "save_steps" in save_config:
        training_args_kwargs["save_steps"] = save_config["save_steps"]

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        max_seq_length=config["model"]["max_seq_length"],
        data_collator=collator,
        formatting_func=lambda x: formatting_func_for_training(x, tokenizer),
        args=TrainingArguments(**training_args_kwargs),
    )

    logger.info("Starting training...")
    trainer.train()
    logger.info("Training complete!")

    # 5. Merge & Save - Crucial for vLLM compatibility in next iteration
    merge_path = os.path.join(
        config["project"]["checkpoint_dir"], f"iter_{args.iter}_merged"
    )
    logger.info(f"Merging weights to {merge_path}...")
    model.save_pretrained_merged(merge_path, tokenizer, save_method="merged_16bit")
    logger.info(f"Merged model saved to {merge_path}")


if __name__ == "__main__":
    main()
