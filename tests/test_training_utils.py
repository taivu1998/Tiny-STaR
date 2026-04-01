import unittest

from src.training_utils import resolve_save_configuration


class TrainingUtilsTest(unittest.TestCase):
    def test_resolve_save_configuration_disables_checkpoints(self):
        config = resolve_save_configuration(
            dataset_size=100,
            per_device_batch_size=4,
            grad_accumulation=2,
            save_checkpoints=False,
            save_freq=1,
            save_total_limit=3,
        )
        self.assertEqual(config, {"save_strategy": "no", "save_total_limit": 0})

    def test_resolve_save_configuration_uses_epoch_saving_for_frequency_one(self):
        config = resolve_save_configuration(
            dataset_size=100,
            per_device_batch_size=4,
            grad_accumulation=2,
            save_checkpoints=True,
            save_freq=1,
            save_total_limit=3,
        )
        self.assertEqual(
            config, {"save_strategy": "epoch", "save_total_limit": 3}
        )

    def test_resolve_save_configuration_uses_step_saving_for_multi_epoch_frequency(self):
        config = resolve_save_configuration(
            dataset_size=100,
            per_device_batch_size=4,
            grad_accumulation=2,
            save_checkpoints=True,
            save_freq=2,
            save_total_limit=3,
        )
        self.assertEqual(config["save_strategy"], "steps")
        self.assertEqual(config["save_total_limit"], 3)
        self.assertEqual(config["save_steps"], 26)


if __name__ == "__main__":
    unittest.main()
