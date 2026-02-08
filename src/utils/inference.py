"""Quick inference validation after training.

Runs a sample prompt through the fine-tuned model to verify it produces
coherent output. This is a smoke test, not a comprehensive evaluation.
"""

import logging
from typing import Any

from transformers import TextStreamer
from unsloth import FastLanguageModel

from src.data.templates import ALPACA_TEMPLATE

logger = logging.getLogger(__name__)


def run_inference_check(
    model: Any,
    tokenizer: Any,
    prompt: str = "Write a paragraph to introduce supervised fine-tuning.",
    max_new_tokens: int = 256,
) -> None:
    """Run a single inference pass to validate the fine-tuned model.

    Puts the model into inference mode, generates a response to a sample
    prompt, and streams the output for visual inspection.

    Args:
        model: Fine-tuned model.
        tokenizer: Tokenizer corresponding to the model.
        prompt: Sample prompt to test generation quality.
        max_new_tokens: Maximum number of tokens to generate.
    """
    logger.info("Running inference validation...")
    model = FastLanguageModel.for_inference(model)
    message = ALPACA_TEMPLATE.format(prompt, "")
    inputs = tokenizer([message], return_tensors="pt").to("cuda")

    text_streamer = TextStreamer(tokenizer)
    _ = model.generate(
        **inputs,
        streamer=text_streamer,
        max_new_tokens=max_new_tokens,
        use_cache=True,
    )
    logger.info("Inference validation completed.")
