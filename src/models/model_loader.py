"""Model loading with 4-bit quantization and LoRA adapter injection.

Uses Unsloth's FastLanguageModel for memory-efficient loading with optional
4-bit quantization via bitsandbytes, and injects Low-Rank Adaptation (LoRA)
matrices into attention and feed-forward layers.
"""

import logging
from typing import Any

from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

logger = logging.getLogger(__name__)


def load_model(
    model_name: str,
    max_seq_length: int = 2048,
    load_in_4bit: bool = False,
    lora_rank: int = 32,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    target_modules: list[str] | None = None,
    chat_template: str = "chatml",
) -> tuple[Any, Any]:
    """Load a pre-trained model with quantization and inject LoRA adapters.

    Args:
        model_name: HuggingFace model ID (e.g., "meta-llama/Llama-3.1-8B").
        max_seq_length: Maximum sequence length for the model.
        load_in_4bit: Whether to load the model in 4-bit quantization.
        lora_rank: Rank of the LoRA decomposition matrices.
        lora_alpha: Scaling factor for LoRA updates.
        lora_dropout: Dropout probability for LoRA layers.
        target_modules: Model layers to apply LoRA to.
        chat_template: Chat template format for the tokenizer.

    Returns:
        Tuple of (model, tokenizer) with LoRA adapters injected.
    """
    if target_modules is None:
        target_modules = [
            "q_proj", "k_proj", "v_proj",
            "up_proj", "down_proj", "o_proj", "gate_proj",
        ]

    logger.info("Loading model '%s' (4-bit=%s)...", model_name, load_in_4bit)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
    )

    logger.info(
        "Injecting LoRA adapters (rank=%d, alpha=%d, modules=%s)...",
        lora_rank, lora_alpha, target_modules,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
    )

    tokenizer = get_chat_template(tokenizer, chat_template=chat_template)

    return model, tokenizer


def check_model_exists(
    model_id: str,
    default_value: str = "mlabonne/TwinLlama-3.1-8B",
) -> str:
    """Verify a HuggingFace model exists, falling back to a default if not.

    Args:
        model_id: HuggingFace model ID to check.
        default_value: Fallback model ID if the target does not exist.

    Returns:
        The validated model ID (original or default).
    """
    api = HfApi()
    try:
        api.model_info(model_id)
        logger.info("Found model '%s' on HuggingFace Hub.", model_id)
    except RepositoryNotFoundError:
        logger.warning(
            "Model '%s' not found. Falling back to '%s'.",
            model_id, default_value,
        )
        model_id = default_value

    return model_id
