from datasets import load_dataset


class GSM8KDataset:
    """
    Wrapper for loading GSM8K dataset from HuggingFace.
    """

    def __init__(self, split="train"):
        """
        Initialize the dataset.

        Args:
            split: Dataset split - "train" or "test"
        """
        self.dataset = load_dataset("gsm8k", "main", split=split)

    def get_data(self):
        """
        Returns list of dicts with question, reasoning, and answer.

        Returns:
            List of dicts with keys:
                - question: The math problem
                - gold_reasoning: The full solution with reasoning
                - ground_truth: Just the final numeric answer (consistent key name)
        """
        # GSM8K answer field contains reasoning + #### + answer.
        # We extract the pure number for validation, but use the question for prompting.
        return [
            {
                "question": x["question"],
                "gold_reasoning": x["answer"],
                "ground_truth": x["answer"].split("####")[-1].strip(),
            }
            for x in self.dataset
        ]

    def __len__(self):
        return len(self.dataset)
