"""Model saving and publishing to HuggingFace Hub.

Merges LoRA adapter weights back into the base model at 16-bit precision
and optionally pushes the merged model to HuggingFace Hub.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def save_model(
    model: Any,
    tokenizer: Any,
    output_dir: str,
    push_to_hub: bool = False,
    repo_id: str | None = None,
) -> None:
    """Save the fine-tuned model with merged LoRA weights.

    Merges the LoRA adapter weights into the base model at 16-bit precision,
    saves locally, and optionally pushes to HuggingFace Hub.

    Args:
        model: Fine-tuned model with LoRA adapters.
        tokenizer: Tokenizer corresponding to the model.
        output_dir: Local directory to save the merged model.
        push_to_hub: Whether to push to HuggingFace Hub.
        repo_id: HuggingFace Hub repository ID for pushing.
    """
    logger.info("Saving merged 16-bit model to '%s'...", output_dir)
    model.save_pretrained_merged(output_dir, tokenizer, save_method="merged_16bit")

    if push_to_hub and repo_id:
        logger.info("Pushing merged model to HuggingFace Hub: '%s'...", repo_id)
        model.push_to_hub_merged(repo_id, tokenizer, save_method="merged_16bit")
        logger.info("Model pushed to '%s'.", repo_id)
