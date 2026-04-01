"""
Templates for Llama-3.1 Instruct.
Accuracy relies on strict adherence to special tokens.
"""

LLAMA_3_CHAT = """<|start_header_id|>system<|end_header_id|>

You are a helpful assistant that solves math problems step-by-step. <|eot_id|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{response}"""

HINT_TEMPLATE = """{question}

Hint: The correct answer is {gold}. Please analyze the problem again, explain your reasoning steps clearly, and ensure you arrive at the correct answer."""


def apply_template(instruction: str, response: str = "") -> str:
    """Standard chat template with instruction and optional response."""
    return LLAMA_3_CHAT.format(instruction=instruction, response=response)


def apply_rationalize_template(question: str, gold_answer: str) -> str:
    """Rationalization template - injects hint but uses correct chat format.

    This properly wraps the hint-injected question in the chat template,
    avoiding double-wrapping that would occur if apply_template was used
    on the hint template output.
    """
    hint_text = HINT_TEMPLATE.format(question=question, gold=gold_answer)
    return LLAMA_3_CHAT.format(instruction=hint_text, response="")


def get_response_template() -> str:
    """Return the exact response template for loss masking in training.
    Must exactly match the prompt template suffix."""
    return "<|start_header_id|>assistant<|end_header_id|>\n\n"
