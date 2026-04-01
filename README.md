# Tiny-STaR

Tiny-STaR is a compact, practical implementation of the **STaR (Self-Taught Reasoner)** training loop for mathematical reasoning with large language models.

It is built around one idea:

> Let the model generate reasoning traces, keep the ones that lead to the correct answer, use hint-based rationalization to recover more useful traces, and fine-tune on the accumulated replay buffer.

This repository focuses on a clear end-to-end workflow for **GSM8K**, using:

- **vLLM** for generation
- **Unsloth + TRL** for LoRA fine-tuning
- **JSONL artifacts** for transparent intermediate state
- **iterative replay-buffer training** for self-improvement across rounds

## Highlights

- End-to-end STaR loop: generate -> filter -> rationalize -> train -> evaluate
- Question-level and sample-level filtering metrics
- Rationalization recovery tracking for failed standard generations
- Replay buffer with trace provenance fields
- Config-driven execution with validation
- Thin, script-based workflow that is easy to inspect and run stage-by-stage

## Table of Contents

1. [What Tiny-STaR Does](#what-tiny-star-does)
2. [How the Pipeline Works](#how-the-pipeline-works)
3. [Repository Layout](#repository-layout)
4. [Requirements](#requirements)
5. [Installation](#installation)
6. [Quick Start](#quick-start)
7. [Commands](#commands)
8. [Artifacts and File Formats](#artifacts-and-file-formats)
9. [Configuration](#configuration)
10. [Pipeline Stages](#pipeline-stages)
11. [Evaluation](#evaluation)
12. [Testing and Validation](#testing-and-validation)
13. [Troubleshooting](#troubleshooting)
14. [Design Notes](#design-notes)
15. [Current Limitations](#current-limitations)
16. [References](#references)

## What Tiny-STaR Does

Tiny-STaR applies the STaR recipe to GSM8K:

1. Load math problems from the GSM8K training split.
2. Ask the model to generate multiple reasoning traces per question.
3. Extract the final answer from each trace and compare it to the ground truth.
4. Keep only correct traces that also look like real reasoning, not just answer-only outputs.
5. For unsolved questions, ask the model to try again with the correct answer injected as a hint.
6. Add accepted traces to a cumulative replay buffer.
7. Fine-tune the model on that replay buffer.
8. Repeat for several iterations.

This creates a self-improving loop where the model increasingly trains on its own successful reasoning traces.

## How the Pipeline Works

```text
GSM8K train questions
        |
        v
standard generation (vLLM)
        |
        v
filtering + answer verification
        |
        +--> valid traces ----------------------+
        |                                       |
        +--> failed questions --> rationalize --+
                                                |
                                                v
                                       replay_buffer.jsonl
                                                |
                                                v
                                       LoRA fine-tuning
                                                |
                                                v
                                      merged checkpoint
                                                |
                                                v
                                         next iteration
```

The implementation is intentionally explicit:

- raw generations are saved to disk
- filter outputs are saved to disk
- the replay buffer is a readable JSONL file
- each stage can be run independently

That makes the system easier to debug than a pipeline that hides all intermediate state in memory.

## Repository Layout

```text
configs/
  config.yaml                Default experiment configuration

scripts/
  generate.py               Standard or rationalized generation
  filter.py                 Answer extraction, filtering, replay buffer update
  train.py                  LoRA fine-tuning and merged checkpoint export
  eval.py                   Baseline and checkpoint evaluation
  run_pipeline.py           Full multi-iteration orchestration
  test_setup.py             Environment and dependency smoke checks

src/
  config_parser.py          Config loading, defaults, validation
  dataset.py                GSM8K dataset wrapper
  prompt_templates.py       Chat and rationalization prompt templates
  training_utils.py         Checkpoint save scheduling helpers
  utils.py                  Logging, seeding, answer extraction/comparison

tests/
  test_config_parser.py
  test_filtering.py
  test_training_utils.py
  test_utils.py
```

## Requirements

### Core runtime

- Python 3.10+
- PyTorch
- `datasets`
- `pandas`
- `pyyaml`
- `transformers`
- `trl`
- `peft`
- `accelerate`

### Generation

- vLLM

### Training

- Unsloth
- GPU-backed PyTorch environment

### Dataset access

- Internet access is needed the first time GSM8K is fetched from Hugging Face unless it is already cached locally.

### Practical hardware guidance

- **Inference + training on the same machine** is the intended workflow.
- A modern NVIDIA GPU is strongly recommended for the full loop.
- CPU-only machines are still useful for config validation, unit tests, and parts of the setup script.

## Installation

### 1. Create and activate a virtual environment

```bash
python3.10 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
make install
```

This will:

- create the expected data and log directories
- install dependencies from `requirements.txt`

If you prefer:

```bash
pip install -r requirements.txt
make dirs
```

### 3. Optional environment variables

```bash
export WANDB_API_KEY="your-wandb-key"
export HF_TOKEN="your-hf-token"
```

`WANDB_API_KEY` is only needed if `training.use_wandb: true`.

## Quick Start

### Run the full loop

```bash
make run
```

### Or run each stage manually

```bash
python scripts/generate.py --config configs/config.yaml --iter 0 --mode standard
python scripts/filter.py --config configs/config.yaml --iter 0
python scripts/generate.py --config configs/config.yaml --iter 0 --mode rationalize
python scripts/filter.py --config configs/config.yaml --iter 0
python scripts/train.py --config configs/config.yaml --iter 0
python scripts/eval.py --config configs/config.yaml --iter 0
```

### Validate your environment first

```bash
make test
```

The setup script is intentionally tolerant:

- missing required Python packages are treated as failures
- GPU-specific issues are reported as warnings when possible
- dataset/network issues are treated as optional warnings

## Commands

### Makefile

```bash
make install
make setup
make run
make eval-baseline
make eval-all
make eval-iter N=1
make test
make clean
make format
```

### `run.sh`

```bash
./run.sh install
./run.sh test
./run.sh eval-base
./run.sh run
./run.sh eval
./run.sh eval-iter 1
```

### Direct script usage

```bash
python scripts/generate.py --config configs/config.yaml --iter 0 --mode standard
python scripts/generate.py --config configs/config.yaml --iter 0 --mode rationalize
python scripts/filter.py --config configs/config.yaml --iter 0
python scripts/train.py --config configs/config.yaml --iter 0
python scripts/eval.py --config configs/config.yaml --iter 0
python scripts/eval.py --config configs/config.yaml --all
python scripts/run_pipeline.py --config configs/config.yaml
```

## Artifacts and File Formats

Tiny-STaR writes intermediate state into `project.output_dir` and checkpoints into `project.checkpoint_dir`.

### Main artifacts

| Path pattern | Produced by | Purpose |
|---|---|---|
| `iter_N_standard.jsonl` | `generate.py --mode standard` | Raw standard generations |
| `iter_N_rationalize.jsonl` | `generate.py --mode rationalize` | Raw rationalized generations |
| `iter_N_valid.jsonl` | `filter.py` | Accepted traces for the current iteration |
| `iter_N_incorrect.jsonl` | `filter.py` | Questions still unsolved after filtering |
| `replay_buffer.jsonl` | `filter.py` | Cumulative accepted traces across iterations |
| `iter_N_lora/` | `train.py` | LoRA training outputs |
| `iter_N_merged/` | `train.py` | Merged model used by the next iteration |
| `eval_results.json` | `eval.py` | Evaluation summary |

### Raw generation schema

Each row in `iter_N_standard.jsonl` or `iter_N_rationalize.jsonl` contains:

| Field | Meaning |
|---|---|
| `question` | Original GSM8K question |
| `generated_text` | Model-generated reasoning trace |
| `ground_truth` | Target final answer |
| `iteration` | Iteration index |
| `mode` | `standard` or `rationalize` |
| `sample_index` | Index within the per-question sample set |

### Valid trace schema

Each row in `iter_N_valid.jsonl` and `replay_buffer.jsonl` contains:

| Field | Meaning |
|---|---|
| `question` | Original question |
| `answer` | Accepted reasoning trace |
| `ground_truth` | Normalized target answer |
| `extracted_answer` | Final answer extracted from the accepted trace |
| `source_mode` | `standard` or `rationalize` |
| `iteration` | Iteration index where the trace was accepted |
| `trace_length_chars` | Length of the accepted trace in characters |

Older replay buffer rows that contain only `question` and `answer` still load correctly; the filter step will preserve compatibility and fill missing metadata columns with null values.

### Incorrect question schema

Each row in `iter_N_incorrect.jsonl` contains:

| Field | Meaning |
|---|---|
| `question` | Question still unsolved after filtering |
| `ground_truth` | Ground-truth final answer |

## Configuration

The default configuration lives in [configs/config.yaml](/Users/vuductai/Documents/Projects/llm/Tiny-STaR/configs/config.yaml).

### Current default config

```yaml
project:
  name: "llama3-star-gsm8k"
  seed: 42
  output_dir: "./data/processed"
  checkpoint_dir: "./data/checkpoints"
  num_iterations: 3

model:
  base_model: "unsloth/Meta-Llama-3.1-8B-Instruct"
  max_seq_length: 2048
  load_in_4bit: true

generation:
  num_samples: 16
  temperature: 0.8
  top_p: 0.95
  batch_size: 512
  rationalization: true

filtering:
  min_trace_length: 50
  skip_solved: true

training:
  batch_size: 4
  grad_accumulation: 4
  learning_rate: 2.0e-4
  epochs: 1
  warmup_ratio: 0.03
  lora_r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  logging_steps: 10
  use_wandb: true
  save_checkpoints: true
  save_freq: 1
  save_total_limit: 3
```

### What each section controls

#### `project`

| Key | Meaning |
|---|---|
| `name` | Human-readable project name |
| `seed` | Global seed used for reproducibility |
| `output_dir` | Directory for JSONL outputs |
| `checkpoint_dir` | Directory for LoRA and merged checkpoints |
| `num_iterations` | Number of full STaR iterations |

#### `model`

| Key | Meaning |
|---|---|
| `base_model` | Base model path or Hugging Face identifier |
| `max_seq_length` | Max context length for both generation and training |
| `load_in_4bit` | Whether Unsloth should load the training model in 4-bit |

#### `generation`

| Key | Meaning |
|---|---|
| `num_samples` | Number of completions generated per question |
| `temperature` | Sampling temperature |
| `top_p` | Nucleus sampling threshold |
| `batch_size` | Number of prompts sent to vLLM per batch |
| `rationalization` | Whether to run the hint-based recovery stage |

#### `filtering`

| Key | Meaning |
|---|---|
| `min_trace_length` | Minimum reasoning-trace length to avoid answer-only drift |
| `skip_solved` | Skip questions already present in the replay buffer |

#### `training`

| Key | Meaning |
|---|---|
| `batch_size` | Per-device training batch size |
| `grad_accumulation` | Gradient accumulation steps |
| `learning_rate` | Optimizer learning rate |
| `epochs` | Number of training epochs per iteration |
| `warmup_ratio` | Warmup ratio for the LR schedule |
| `lora_r` | LoRA rank |
| `lora_alpha` | LoRA alpha |
| `lora_dropout` | LoRA dropout |
| `logging_steps` | Logging frequency during training |
| `use_wandb` | Enable or disable WandB reporting |
| `save_checkpoints` | Whether to save checkpoints during training |
| `save_freq` | Save every `N` epochs; `1` means epoch-level saving |
| `save_total_limit` | Maximum number of checkpoints to retain |

### Config validation

`src/config_parser.py` validates:

- presence of required sections
- positive integer fields
- boolean fields
- `top_p` range
- non-negative warmup and filtering settings

That means obvious configuration mistakes fail early instead of producing confusing runtime behavior later.

## Pipeline Stages

## 1. Generation

Script: `scripts/generate.py`

Modes:

- `standard`: run on GSM8K training questions
- `rationalize`: run only on `iter_N_incorrect.jsonl` with answer-hint injection

Key behaviors:

- loads the base model for iteration `0`
- loads `iter_{N-1}_merged` for later iterations when available
- respects `generation.batch_size` by chunking prompt execution explicitly
- writes all raw generations to JSONL

Rationalization uses the current prompt template:

```text
Hint: The correct answer is {gold}. Please analyze the problem again,
explain your reasoning steps clearly, and ensure you arrive at the correct answer.
```

## 2. Filtering

Script: `scripts/filter.py`

Filtering is where most of the STaR data-quality logic lives.

It does the following:

1. Reads raw generation files.
2. Groups samples by question.
3. Extracts final answers using regex heuristics.
4. Compares extracted answers to the ground truth with normalization.
5. Rejects traces that are correct but too short.
6. Accepts at most one trace per question per mode per iteration.
7. Reconciles standard and rationalized outcomes correctly.
8. Updates `replay_buffer.jsonl`.

### Answer extraction order

The answer extraction logic checks:

1. `\boxed{...}`
2. `#### answer`
3. the last numeric token in the trace

### Filtering metrics

The filter now tracks both question-level and sample-level metrics.

For each mode, it logs:

- `questions_solved / questions_total`
- `correct_samples / samples_total`
- `correct-but-too-short` sample count

This avoids the older ambiguity where one metric mixed question counts and sample counts.

### Rationalization recovery

The filter also reports how many standard-generation failures were recovered during rationalization.

That is important for understanding whether hint injection is actually adding useful data or just extra runtime.

## 3. Training

Script: `scripts/train.py`

Training uses:

- Unsloth for efficient model loading and LoRA wrapping
- TRL `SFTTrainer`
- completion-only loss masking

The training data comes entirely from `replay_buffer.jsonl`.

### Training flow

1. Load the replay buffer.
2. Resolve the training model:
   - base model for iteration `0`
   - previous merged checkpoint for later iterations
3. Apply LoRA adapters.
4. Format the replay buffer rows into the chat template.
5. Train only on the assistant portion of the prompt.
6. Merge and save weights to `iter_N_merged`.

### Checkpoint saving

Checkpoint behavior is derived from:

- `save_checkpoints`
- `save_freq`
- `save_total_limit`

If `save_freq == 1`, saving happens once per epoch.

If `save_freq > 1`, the code converts that into a step-based save interval that corresponds to every `N` epochs.

## 4. Evaluation

Script: `scripts/eval.py`

Evaluation runs on the GSM8K test split and supports:

- baseline evaluation with `--iter 0`
- a specific iteration with `--iter N`
- all available checkpoints with `--all`
- any custom model path with `--model /path/to/model`

The evaluation loop uses greedy decoding and reports:

- accuracy
- number correct
- total questions

## 5. Orchestration

Script: `scripts/run_pipeline.py`

For each iteration:

1. standard generation
2. filtering
3. optional rationalization generation
4. filtering again
5. training

This script is intentionally simple and stage-oriented. It relies on subprocess boundaries to keep inference and training separate.

## Evaluation

### Evaluate the baseline

```bash
python scripts/eval.py --config configs/config.yaml --iter 0
```

### Evaluate one trained iteration

```bash
python scripts/eval.py --config configs/config.yaml --iter 1
```

### Evaluate all available checkpoints

```bash
python scripts/eval.py --config configs/config.yaml --all
```

### Evaluate an arbitrary model path

```bash
python scripts/eval.py --config configs/config.yaml --model /path/to/model
```

### Iteration mapping

The evaluation naming is:

- `iter 0` -> baseline model, before any STaR training
- `iter 1` -> checkpoint `iter_0_merged`
- `iter 2` -> checkpoint `iter_1_merged`
- and so on

## Testing and Validation

### Compile-time check

```bash
venv/bin/python -m compileall src scripts tests
```

### Unit tests

```bash
venv/bin/python -m unittest discover -s tests
```

Current regression coverage focuses on:

- answer extraction and normalization
- numeric answer comparison robustness
- rationalized recovery removing stale failures
- question-level vs sample-level filter metrics
- config defaults and validation
- checkpoint save scheduling behavior

### Setup validation

```bash
venv/bin/python scripts/test_setup.py
```

The setup script checks:

- core Python imports
- ML dependency imports
- prompt and config helpers
- directory creation
- optional dataset access

It is designed to be informative even on CPU-only or offline machines.

## Troubleshooting

### GPU not available

Symptoms:

- Unsloth import warns that no torch accelerator is available
- training cannot proceed

Notes:

- this is expected on CPU-only systems
- the setup script reports this as an optional runtime warning
- full training still requires a supported GPU environment

### GSM8K cannot be downloaded

Symptoms:

- dataset loading fails with Hugging Face connectivity or cache errors

Fixes:

- verify internet access
- authenticate if needed with `HF_TOKEN`
- retry after the dataset is cached locally

### Out-of-memory during generation

Try lowering:

```yaml
generation:
  batch_size: 128
  num_samples: 8
```

### Out-of-memory during training

Try lowering:

```yaml
training:
  batch_size: 2
  grad_accumulation: 8
  lora_r: 8
```

### No improvement after an iteration

Check:

- whether rationalization is enabled
- whether `min_trace_length` is too strict or too lenient
- whether the replay buffer is actually growing
- whether the accepted traces look like useful reasoning rather than weak answer-only shortcuts

### Missing checkpoint path

Remember:

- `iter_0_merged` is the model after the first training run
- `iter_1_merged` is the model after the second training run

## Design Notes

### Why JSONL everywhere?

JSONL makes the system:

- easy to inspect
- easy to diff mentally
- easy to recover after partial failures
- easy to test with tiny synthetic fixtures

### Why keep generation and training separate?

Because vLLM inference and Unsloth training have different runtime needs, and many single-GPU setups cannot comfortably host both at once.

### Why keep only a limited number of accepted traces per question?

The filter accepts at most one trace per question per mode per iteration. This keeps the replay buffer from being dominated by easy questions with many redundant successful samples.

### Why track both sample-level and question-level metrics?

Because they answer different questions:

- sample-level metrics tell you how often an individual generation is correct
- question-level metrics tell you how often the system solved the problem at all

For best-of-N generation, question-level success is usually the more meaningful STaR metric.

## Current Limitations

- GSM8K is the only built-in dataset
- prompt families are not yet versioned
- the orchestration script is still script-first rather than module-first
- evaluation outputs are still summary-oriented rather than analysis-heavy
- no true CI pipeline is included in this local workspace
- full end-to-end validation still depends on GPU availability and dataset/model access

## References

### STaR paper

Eric Zelikman, Yuhuai Wu, Noah Goodman.  
**STaR: Self-Taught Reasoner Bootstrapping Reasoning With Reasoning.**  
[https://arxiv.org/abs/2203.14465](https://arxiv.org/abs/2203.14465)

### Related tooling

- [vLLM](https://github.com/vllm-project/vllm)
- [Unsloth](https://github.com/unslothai/unsloth)
- [TRL](https://github.com/huggingface/trl)
- [GSM8K](https://github.com/openai/grade-school-math)

## Final Notes

Tiny-STaR is intentionally transparent rather than magical. The project is at its best when you inspect the intermediate files, study what gets accepted into the replay buffer, and treat the loop as an experiment you can reason about, not just a button to press.

If you are extending it, the most valuable next improvements are usually:

- richer replay-buffer analysis
- better evaluation reports
- dataset abstraction beyond GSM8K
- more configurable prompt families
