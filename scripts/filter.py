import sys
import os
from dataclasses import dataclass
from typing import Dict, List, Any

import pandas as pd

sys.path.append(os.getcwd())
from src.config_parser import load_config, parse_args
from src.utils import (
    extract_answer,
    is_equivalent,
    normalize_answer_value,
    setup_logging,
)

logger = setup_logging("Filter")

# Default minimum trace length (can be overridden in config)
DEFAULT_MIN_TRACE_LENGTH = 50  # characters, roughly ~15-20 tokens
VALID_TRACE_COLUMNS = [
    "question",
    "answer",
    "ground_truth",
    "extracted_answer",
    "source_mode",
    "iteration",
    "trace_length_chars",
]
INCORRECT_COLUMNS = ["question", "ground_truth"]


@dataclass
class ModeStats:
    samples_total: int = 0
    questions_total: int = 0
    correct_samples: int = 0
    questions_solved: int = 0
    too_short_correct_samples: int = 0

    @property
    def question_pass_rate(self) -> float:
        if self.questions_total == 0:
            return 0.0
        return self.questions_solved / self.questions_total * 100

    @property
    def sample_correct_rate(self) -> float:
        if self.samples_total == 0:
            return 0.0
        return self.correct_samples / self.samples_total * 100


def is_valid_trace(text: str, min_length: int) -> bool:
    """
    Check if a trace is valid (not too short).
    Prevents format drift where model learns to output just the answer.
    """
    if not text:
        return False
    if len(text.strip()) < min_length:
        return False
    return True


def ensure_question_state(
    question_states: Dict[str, Dict[str, Any]], question: str, ground_truth: Any
) -> Dict[str, Any]:
    normalized_ground_truth = normalize_answer_value(ground_truth)
    state = question_states.setdefault(
        question,
        {
            "ground_truth": normalized_ground_truth,
            "standard_samples_seen": 0,
            "standard_solved": False,
            "rationalize_samples_seen": 0,
            "rationalize_solved": False,
            "final_solved": False,
        },
    )
    if state["ground_truth"] is None and normalized_ground_truth is not None:
        state["ground_truth"] = normalized_ground_truth
    return state


def process_file(
    filepath: str,
    mode: str,
    min_trace_length: int,
    iteration: int,
    question_states: Dict[str, Dict[str, Any]],
    valid_traces: List[Dict[str, Any]],
) -> ModeStats:
    stats = ModeStats()

    if not os.path.exists(filepath):
        logger.info(f"File not found (skipping): {filepath}")
        return stats

    try:
        df = pd.read_json(filepath, lines=True)
    except Exception as e:
        logger.error(f"Error reading {filepath}: {e}")
        return stats

    if df.empty:
        logger.info(f"Empty file: {filepath}")
        return stats

    stats.samples_total = len(df)

    # Group by question to see if ANY sample passed. Keep source order for reproducibility.
    for question, group in df.groupby("question", sort=False):
        stats.questions_total += 1
        ground_truth = group.iloc[0].get("ground_truth")
        state = ensure_question_state(question_states, question, ground_truth)
        state[f"{mode}_samples_seen"] += len(group)

        accepted_trace = None
        for _, row in group.iterrows():
            generated_text = row.get("generated_text", "")
            extracted = extract_answer(generated_text)

            if not is_equivalent(extracted, state["ground_truth"]):
                continue

            stats.correct_samples += 1

            if not is_valid_trace(generated_text, min_trace_length):
                stats.too_short_correct_samples += 1
                continue

            if accepted_trace is None:
                accepted_trace = {
                    "question": question,
                    "answer": generated_text,
                    "ground_truth": state["ground_truth"],
                    "extracted_answer": normalize_answer_value(extracted),
                    "source_mode": mode,
                    "iteration": iteration,
                    "trace_length_chars": len(generated_text.strip()),
                }

        if accepted_trace is not None:
            valid_traces.append(accepted_trace)
            stats.questions_solved += 1
            state[f"{mode}_solved"] = True
            state["final_solved"] = True

    return stats


def write_jsonl(path: str, records: List[Dict[str, Any]], columns: List[str]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        df = pd.DataFrame(columns=columns)
    else:
        for column in columns:
            if column not in df.columns:
                df[column] = None
        df = df[columns]
    df.to_json(path, orient="records", lines=True)
    return df


def log_mode_stats(mode: str, stats: ModeStats) -> None:
    if stats.samples_total == 0 and stats.questions_total == 0:
        return

    logger.info(
        "%s: %d/%d questions solved (%.1f%%), %d/%d correct samples (%.1f%%), %d correct-but-too-short",
        mode.capitalize(),
        stats.questions_solved,
        stats.questions_total,
        stats.question_pass_rate,
        stats.correct_samples,
        stats.samples_total,
        stats.sample_correct_rate,
        stats.too_short_correct_samples,
    )


def filter_iteration(config: dict, iteration: int) -> Dict[str, Any]:
    min_trace_length = config.get("filtering", {}).get(
        "min_trace_length", DEFAULT_MIN_TRACE_LENGTH
    )

    logger.info(f"=== Filtering Iteration {iteration} ===")

    raw_std = os.path.join(
        config["project"]["output_dir"], f"iter_{iteration}_standard.jsonl"
    )
    raw_rat = os.path.join(
        config["project"]["output_dir"], f"iter_{iteration}_rationalize.jsonl"
    )

    valid_out = os.path.join(
        config["project"]["output_dir"], f"iter_{iteration}_valid.jsonl"
    )
    incorrect_out = os.path.join(
        config["project"]["output_dir"], f"iter_{iteration}_incorrect.jsonl"
    )
    buffer_out = os.path.join(config["project"]["output_dir"], "replay_buffer.jsonl")

    os.makedirs(os.path.dirname(valid_out), exist_ok=True)

    valid_traces: List[Dict[str, Any]] = []
    question_states: Dict[str, Dict[str, Any]] = {}

    stats = {
        "standard": process_file(
            filepath=raw_std,
            mode="standard",
            min_trace_length=min_trace_length,
            iteration=iteration,
            question_states=question_states,
            valid_traces=valid_traces,
        ),
        "rationalize": process_file(
            filepath=raw_rat,
            mode="rationalize",
            min_trace_length=min_trace_length,
            iteration=iteration,
            question_states=question_states,
            valid_traces=valid_traces,
        ),
    }

    logger.info("--- Filter Statistics ---")
    log_mode_stats("standard", stats["standard"])
    log_mode_stats("rationalize", stats["rationalize"])

    if valid_traces:
        df_valid = pd.DataFrame(valid_traces).drop_duplicates(subset=["question", "answer"])
        df_valid = write_jsonl(valid_out, df_valid.to_dict(orient="records"), VALID_TRACE_COLUMNS)
        logger.info(f"Saved {len(df_valid)} valid traces to {valid_out}")
    else:
        df_valid = write_jsonl(valid_out, [], VALID_TRACE_COLUMNS)
        logger.warning("No valid traces found!")

    standard_questions = {
        question
        for question, state in question_states.items()
        if state["standard_samples_seen"] > 0
    }
    all_processed_questions = (
        standard_questions
        if standard_questions
        else {
            question
            for question, state in question_states.items()
            if state["standard_samples_seen"] > 0 or state["rationalize_samples_seen"] > 0
        }
    )
    solved_questions = {
        question for question, state in question_states.items() if state["final_solved"]
    }
    standard_solved_questions = {
        question
        for question, state in question_states.items()
        if state["standard_solved"]
    }
    standard_failed_questions = standard_questions - standard_solved_questions
    rationalize_recovered = {
        question
        for question, state in question_states.items()
        if state["rationalize_solved"] and not state["standard_solved"]
    }
    failed_questions = [
        {
            "question": question,
            "ground_truth": question_states[question]["ground_truth"],
        }
        for question in all_processed_questions
        if not question_states[question]["final_solved"]
    ]

    df_incorrect = write_jsonl(incorrect_out, failed_questions, INCORRECT_COLUMNS)
    if failed_questions:
        logger.info(f"Saved {len(df_incorrect)} failed questions for rationalization")
    else:
        logger.info("No failed questions (all solved!)")

    if os.path.exists(buffer_out):
        try:
            df_buffer = pd.read_json(buffer_out, lines=True)
        except Exception as e:
            logger.warning(f"Error reading buffer: {e}. Starting fresh.")
            df_buffer = pd.DataFrame(columns=VALID_TRACE_COLUMNS)
    else:
        df_buffer = pd.DataFrame(columns=VALID_TRACE_COLUMNS)

    if df_buffer.empty:
        df_combined = df_valid.copy()
    elif df_valid.empty:
        df_combined = df_buffer.copy()
    else:
        df_combined = pd.concat([df_buffer, df_valid], ignore_index=True)
        df_combined = df_combined.drop_duplicates(subset=["question", "answer"])

    for column in VALID_TRACE_COLUMNS:
        if column not in df_combined.columns:
            df_combined[column] = None
    df_combined = df_combined[VALID_TRACE_COLUMNS]
    df_combined.to_json(buffer_out, orient="records", lines=True)
    logger.info(f"Replay Buffer Updated. Total Size: {len(df_combined)}")

    denominator = len(all_processed_questions)
    if denominator > 0:
        overall_pass = len(solved_questions) / denominator * 100
        logger.info(
            "Overall Pass Rate: %d/%d questions solved (%.1f%%)",
            len(solved_questions),
            denominator,
            overall_pass,
        )
    if standard_failed_questions:
        logger.info(
            "Rationalization recovered %d/%d standard failures",
            len(rationalize_recovered),
            len(standard_failed_questions),
        )

    return {
        "valid_count": len(df_valid),
        "incorrect_count": len(df_incorrect),
        "buffer_size": len(df_combined),
        "solved_questions": solved_questions,
        "all_processed_questions": all_processed_questions,
        "rationalize_recovered": rationalize_recovered,
        "stats": {
            mode: {
                "samples_total": mode_stats.samples_total,
                "questions_total": mode_stats.questions_total,
                "correct_samples": mode_stats.correct_samples,
                "questions_solved": mode_stats.questions_solved,
                "too_short_correct_samples": mode_stats.too_short_correct_samples,
                "question_pass_rate": mode_stats.question_pass_rate,
                "sample_correct_rate": mode_stats.sample_correct_rate,
            }
            for mode, mode_stats in stats.items()
        },
    }


def main():
    args = parse_args()
    config = load_config(args.config)
    filter_iteration(config, args.iter)


if __name__ == "__main__":
    main()
