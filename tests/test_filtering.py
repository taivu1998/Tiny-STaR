import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.filter import filter_iteration


class FilteringTest(unittest.TestCase):
    def make_config(self, output_dir: str):
        return {
            "project": {
                "name": "tiny-star-test",
                "seed": 42,
                "output_dir": output_dir,
                "checkpoint_dir": str(Path(output_dir) / "checkpoints"),
                "num_iterations": 1,
            },
            "model": {
                "base_model": "dummy",
                "max_seq_length": 128,
                "load_in_4bit": False,
            },
            "generation": {
                "num_samples": 3,
                "temperature": 0.8,
                "top_p": 0.95,
                "batch_size": 2,
                "rationalization": True,
            },
            "filtering": {
                "min_trace_length": 1,
                "skip_solved": True,
            },
            "training": {
                "batch_size": 1,
                "grad_accumulation": 1,
                "learning_rate": 1e-4,
                "epochs": 1,
                "lora_r": 8,
                "lora_alpha": 16,
                "lora_dropout": 0.0,
                "logging_steps": 10,
                "use_wandb": False,
                "save_checkpoints": False,
                "save_freq": 1,
                "save_total_limit": 1,
            },
        }

    def write_jsonl(self, path: Path, rows):
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    def test_rationalized_success_is_removed_from_incorrect(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "out"
            output_dir.mkdir(parents=True, exist_ok=True)
            config = self.make_config(str(output_dir))

            self.write_jsonl(
                output_dir / "iter_0_standard.jsonl",
                [
                    {
                        "question": "q1",
                        "generated_text": "wrong #### 41",
                        "ground_truth": 42,
                    }
                ],
            )
            self.write_jsonl(
                output_dir / "iter_0_rationalize.jsonl",
                [
                    {
                        "question": "q1",
                        "generated_text": "reasoning #### 42",
                        "ground_truth": 42,
                    }
                ],
            )

            summary = filter_iteration(config, 0)

            incorrect_df = pd.read_json(
                output_dir / "iter_0_incorrect.jsonl", lines=True
            )
            valid_df = pd.read_json(output_dir / "iter_0_valid.jsonl", lines=True)

            self.assertEqual(summary["incorrect_count"], 0)
            self.assertEqual(len(incorrect_df), 0)
            self.assertEqual(summary["valid_count"], 1)
            self.assertEqual(len(valid_df), 1)
            self.assertEqual(summary["solved_questions"], {"q1"})
            self.assertEqual(summary["rationalize_recovered"], {"q1"})

    def test_filter_metrics_separate_samples_from_questions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "out"
            output_dir.mkdir(parents=True, exist_ok=True)
            config = self.make_config(str(output_dir))

            self.write_jsonl(
                output_dir / "iter_0_standard.jsonl",
                [
                    {
                        "question": "q1",
                        "generated_text": "trace one #### 5",
                        "ground_truth": 5,
                    },
                    {
                        "question": "q1",
                        "generated_text": "trace two #### 5",
                        "ground_truth": 5,
                    },
                    {
                        "question": "q1",
                        "generated_text": "trace three #### 4",
                        "ground_truth": 5,
                    },
                ],
            )

            summary = filter_iteration(config, 0)
            stats = summary["stats"]["standard"]

            self.assertEqual(stats["samples_total"], 3)
            self.assertEqual(stats["questions_total"], 1)
            self.assertEqual(stats["correct_samples"], 2)
            self.assertEqual(stats["questions_solved"], 1)
            self.assertAlmostEqual(stats["question_pass_rate"], 100.0)
            self.assertAlmostEqual(stats["sample_correct_rate"], 200 / 3, places=4)


if __name__ == "__main__":
    unittest.main()
