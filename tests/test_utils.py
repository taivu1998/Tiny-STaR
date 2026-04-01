import unittest

import numpy as np

from src.utils import extract_answer, is_equivalent, normalize_answer_value


class UtilsTest(unittest.TestCase):
    def test_extract_answer_handles_common_formats(self):
        self.assertEqual(extract_answer("The answer is #### 42"), "42")
        self.assertEqual(extract_answer(r"\boxed{123}"), "123")
        self.assertEqual(extract_answer("Values: 10, 20, 30"), "30")

    def test_normalize_answer_value_handles_numeric_types(self):
        self.assertEqual(normalize_answer_value(np.int64(42)), "42")
        self.assertEqual(normalize_answer_value(np.float64(3.5)), "3.5")
        self.assertEqual(normalize_answer_value("1,234"), "1234")
        self.assertIsNone(normalize_answer_value(None))

    def test_is_equivalent_handles_pandas_like_numeric_ground_truths(self):
        self.assertTrue(is_equivalent("42", np.int64(42)))
        self.assertTrue(is_equivalent("42.0", np.int64(42)))
        self.assertTrue(is_equivalent("1,234", "1234"))
        self.assertFalse(is_equivalent("41", np.int64(42)))


if __name__ == "__main__":
    unittest.main()
