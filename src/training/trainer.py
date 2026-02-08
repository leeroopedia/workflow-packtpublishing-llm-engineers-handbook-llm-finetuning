"""Training loop execution for SFT and DPO fine-tuning.

Wraps TRL's SFTTrainer and DPOTrainer with the appropriate configuration
for Llama-3.1-8B fine-tuning using QLoRA and 8-bit AdamW.
"""

import logging
from typing import Any

from datasets import DatasetDict
from transformers import TrainingArguments
from trl import DPOConfig, DPOTrainer, SFTTrainer
from unsloth import is_bfloat16_supported

logger = logging.getLogger(__name__)


def run_sft(
    model: Any,
    tokenizer: Any,
    dataset: DatasetDict,
    max_seq_length: int = 2048,
    output_dir: str = "./output_sft",
    learning_rate: float = 3e-4,
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    weight_decay: float = 0.01,
    lr_scheduler_type: str = "linear",
    warmup_steps: int = 10,
    optim: str = "adamw_8bit",
    logging_steps: int = 1,
    report_to: str = "comet_ml",
    seed: int = 0,
) -> Any:
    """Run supervised fine-tuning using TRL's SFTTrainer.

    Args:
        model: Pre-trained model with LoRA adapters.
        tokenizer: Tokenizer corresponding to the model.
        dataset: DatasetDict with "train" and "test" splits.
        max_seq_length: Maximum sequence length for training.
        output_dir: Directory for checkpoints and logs.
        learning_rate: Peak learning rate.
        num_train_epochs: Number of training epochs.
        per_device_train_batch_size: Batch size per device.
        gradient_accumulation_steps: Steps before gradient update.
        weight_decay: Weight decay coefficient.
        lr_scheduler_type: Learning rate scheduler type.
        warmup_steps: Number of warmup steps.
        optim: Optimizer name.
        logging_steps: Log every N steps.
        report_to: Experiment tracking backend.
        seed: Random seed for reproducibility.

    Returns:
        The trained model.
    """
    logger.info("Starting SFT training for %d epochs...", num_train_epochs)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=2,
        packing=True,
        args=TrainingArguments(
            learning_rate=learning_rate,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=logging_steps,
            optim=optim,
            weight_decay=weight_decay,
            lr_scheduler_type=lr_scheduler_type,
            per_device_eval_batch_size=per_device_train_batch_size,
            warmup_steps=warmup_steps,
            output_dir=output_dir,
            report_to=report_to,
            seed=seed,
        ),
    )

    trainer.train()
    logger.info("SFT training completed.")

    return model


def run_dpo(
    model: Any,
    tokenizer: Any,
    dataset: DatasetDict,
    max_seq_length: int = 2048,
    output_dir: str = "./output_dpo",
    learning_rate: float = 2e-6,
    num_train_epochs: int = 1,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    beta: float = 0.5,
    weight_decay: float = 0.01,
    lr_scheduler_type: str = "linear",
    warmup_steps: int = 10,
    optim: str = "adamw_8bit",
    logging_steps: int = 1,
    report_to: str = "comet_ml",
    seed: int = 0,
) -> Any:
    """Run Direct Preference Optimization using TRL's DPOTrainer.

    Args:
        model: SFT-trained model with LoRA adapters.
        tokenizer: Tokenizer corresponding to the model.
        dataset: DatasetDict with "train" and "test" splits containing
            prompt/chosen/rejected columns.
        max_seq_length: Maximum sequence length for training.
        output_dir: Directory for checkpoints and logs.
        learning_rate: Peak learning rate.
        num_train_epochs: Number of training epochs.
        per_device_train_batch_size: Batch size per device.
        gradient_accumulation_steps: Steps before gradient update.
        beta: DPO beta parameter controlling deviation from reference policy.
        weight_decay: Weight decay coefficient.
        lr_scheduler_type: Learning rate scheduler type.
        warmup_steps: Number of warmup steps.
        optim: Optimizer name.
        logging_steps: Log every N steps.
        report_to: Experiment tracking backend.
        seed: Random seed for reproducibility.

    Returns:
        The trained model.
    """
    logger.info("Starting DPO training for %d epoch(s) (beta=%.2f)...", num_train_epochs, beta)

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        tokenizer=tokenizer,
        beta=beta,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        max_length=max_seq_length // 2,
        max_prompt_length=max_seq_length // 2,
        args=DPOConfig(
            learning_rate=learning_rate,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            optim=optim,
            weight_decay=weight_decay,
            lr_scheduler_type=lr_scheduler_type,
            per_device_eval_batch_size=per_device_train_batch_size,
            warmup_steps=warmup_steps,
            output_dir=output_dir,
            eval_steps=0.2,
            logging_steps=logging_steps,
            report_to=report_to,
            seed=seed,
        ),
    )

    trainer.train()
    logger.info("DPO training completed.")

    return model
