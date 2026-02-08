"""Dataset loading and formatting for SFT and DPO fine-tuning.

Loads datasets from HuggingFace Hub and formats them into the Alpaca
prompt template for supervised fine-tuning, or into prompt/chosen/rejected
triples for direct preference optimization.
"""

import logging
from typing import Any

from datasets import DatasetDict, concatenate_datasets, load_dataset

from src.data.templates import ALPACA_TEMPLATE

logger = logging.getLogger(__name__)


def load_sft_dataset(
    workspace: str,
    dataset_name: str = "llmtwin",
    supplementary_dataset: str = "mlabonne/FineTome-Alpaca-100k",
    supplementary_samples: int = 10_000,
    eos_token: str = "",
    test_size: float = 0.05,
    is_dummy: bool = False,
) -> DatasetDict:
    """Load and format datasets for supervised fine-tuning.

    Combines the custom instruction dataset with a public supplementary
    dataset, formats each sample using the Alpaca prompt template, and
    splits into train/test sets.

    Args:
        workspace: HuggingFace workspace containing the custom dataset.
        dataset_name: Name of the custom instruction dataset.
        supplementary_dataset: Full path to the supplementary dataset.
        supplementary_samples: Number of samples to take from supplementary data.
        eos_token: End-of-sequence token to append to each sample.
        test_size: Fraction of data to reserve for evaluation.
        is_dummy: If True, limit the dataset to 400 samples for testing.

    Returns:
        DatasetDict with "train" and "test" splits.
    """

    def format_samples_sft(examples: dict[str, Any]) -> dict[str, list[str]]:
        text = []
        for instruction, output in zip(
            examples["instruction"], examples["output"], strict=False
        ):
            message = ALPACA_TEMPLATE.format(instruction, output) + eos_token
            text.append(message)
        return {"text": text}

    logger.info("Loading SFT datasets from HuggingFace Hub...")
    dataset_primary = load_dataset(f"{workspace}/{dataset_name}", split="train")
    dataset_supplementary = load_dataset(
        supplementary_dataset, split=f"train[:{supplementary_samples}]"
    )
    dataset = concatenate_datasets([dataset_primary, dataset_supplementary])

    if is_dummy:
        try:
            dataset = dataset.select(range(400))
        except Exception:
            logger.warning("Failed to trim dataset to 400 samples in dummy mode.")

    logger.info("Loaded SFT dataset with %d samples.", len(dataset))

    dataset = dataset.map(
        format_samples_sft, batched=True, remove_columns=dataset.column_names
    )
    dataset = dataset.train_test_split(test_size=test_size)

    logger.info(
        "SFT split: %d train, %d test.",
        len(dataset["train"]),
        len(dataset["test"]),
    )
    return dataset


def load_dpo_dataset(
    workspace: str,
    dataset_name: str = "llmtwin-dpo",
    eos_token: str = "",
    test_size: float = 0.05,
    is_dummy: bool = False,
) -> DatasetDict:
    """Load and format a preference dataset for DPO training.

    Loads the preference dataset and formats each sample into the Alpaca
    prompt template with chosen/rejected response pairs.

    Args:
        workspace: HuggingFace workspace containing the DPO dataset.
        dataset_name: Name of the preference dataset.
        eos_token: End-of-sequence token to append to responses.
        test_size: Fraction of data to reserve for evaluation.
        is_dummy: If True, limit the dataset to 400 samples for testing.

    Returns:
        DatasetDict with "train" and "test" splits.
    """

    def format_samples_dpo(example: dict[str, str]) -> dict[str, str]:
        return {
            "prompt": ALPACA_TEMPLATE.format(example["prompt"], ""),
            "chosen": example["chosen"] + eos_token,
            "rejected": example["rejected"] + eos_token,
        }

    logger.info("Loading DPO dataset from HuggingFace Hub...")
    dataset = load_dataset(f"{workspace}/{dataset_name}", split="train")

    if is_dummy:
        try:
            dataset = dataset.select(range(400))
        except Exception:
            logger.warning("Failed to trim dataset to 400 samples in dummy mode.")

    logger.info("Loaded DPO dataset with %d samples.", len(dataset))

    dataset = dataset.map(format_samples_dpo)
    dataset = dataset.train_test_split(test_size=test_size)

    logger.info(
        "DPO split: %d train, %d test.",
        len(dataset["train"]),
        len(dataset["test"]),
    )
    return dataset
