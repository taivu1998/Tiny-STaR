import tempfile
import textwrap
import unittest
from pathlib import Path

from src.config_parser import load_config


class ConfigParserTest(unittest.TestCase):
    def test_load_config_applies_defaults(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    project:
                      name: test
                      seed: 0
                      output_dir: ./data/processed
                      checkpoint_dir: ./data/checkpoints
                      num_iterations: 1
                    model:
                      base_model: test-model
                      max_seq_length: 128
                      load_in_4bit: false
                    generation:
                      num_samples: 1
                      temperature: 0.1
                      top_p: 0.9
                    filtering: {}
                    training:
                      batch_size: 1
                      grad_accumulation: 1
                      learning_rate: 0.0001
                      epochs: 1
                      lora_r: 8
                      lora_alpha: 16
                      lora_dropout: 0.0
                    """
                ),
                encoding="utf-8",
            )

            config = load_config(str(config_path))

            self.assertEqual(config["generation"]["batch_size"], 128)
            self.assertTrue(config["generation"]["rationalization"])
            self.assertTrue(config["filtering"]["skip_solved"])
            self.assertEqual(config["training"]["logging_steps"], 10)
            self.assertEqual(config["training"]["save_freq"], 1)

    def test_load_config_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    project:
                      name: test
                      seed: 42
                      output_dir: ./data/processed
                      checkpoint_dir: ./data/checkpoints
                      num_iterations: 1
                    model:
                      base_model: test-model
                      max_seq_length: 128
                      load_in_4bit: false
                    generation:
                      num_samples: 1
                      temperature: 0.1
                      top_p: 0.9
                      batch_size: 0
                      rationalization: true
                    filtering:
                      min_trace_length: 10
                      skip_solved: true
                    training:
                      batch_size: 1
                      grad_accumulation: 1
                      learning_rate: 0.0001
                      epochs: 1
                      lora_r: 8
                      lora_alpha: 16
                      lora_dropout: 0.0
                      logging_steps: 10
                      use_wandb: false
                      save_checkpoints: true
                      save_freq: 1
                      save_total_limit: 1
                    """
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                load_config(str(config_path))


if __name__ == "__main__":
    unittest.main()
