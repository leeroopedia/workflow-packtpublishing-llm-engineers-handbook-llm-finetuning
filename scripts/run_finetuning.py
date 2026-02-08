#!/usr/bin/env python3
"""Local fine-tuning entry point for SFT and DPO training.

Runs the complete fine-tuning pipeline locally: loads the model with
quantization and LoRA, prepares the dataset, trains, validates via
inference, and saves/publishes the result.

Usage:
    python scripts/run_finetuning.py --config config/default.yaml
    python scripts/run_finetuning.py --config config/experiments/sft_full.yaml
    python scripts/run_finetuning.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_dpo_dataset, load_sft_dataset
from src.models.model_loader import check_model_exists, load_model
from src.training.trainer import run_dpo, run_sft
from src.utils.config import load_config
from src.utils.inference import run_inference_check
from src.utils.saver import save_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--finetuning-type", type=str, choices=["sft", "dpo"],
        help="Override finetuning type from config.",
    )
    parser.add_argument(
        "--is-dummy", action="store_true",
        help="Override dummy mode (use small dataset for testing).",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    finetuning_type = args.finetuning_type or config.get("finetuning_type", "sft")
    is_dummy = args.is_dummy or config.get("is_dummy", False)

    model_cfg = config.get("model", {})
    lora_cfg = config.get("lora", {})
    training_cfg = config.get("training", {})
    dataset_cfg = config.get("dataset", {})
    output_cfg = config.get("output", {})
    tracking_cfg = config.get("tracking", {})

    if is_dummy:
        logger.info("Running in DUMMY mode (reduced dataset and epochs).")

    # Determine model name
    if finetuning_type == "sft":
        model_name = model_cfg.get("base_model", "meta-llama/Llama-3.1-8B")
        logger.info("SFT: loading base model '%s'.", model_name)
    else:
        workspace = dataset_cfg.get("huggingface_workspace", "mlabonne")
        sft_repo = output_cfg.get("sft_repo_id", "TwinLlama-3.1-8B")
        model_name = f"{workspace}/{sft_repo}"
        model_name = check_model_exists(model_name)
        logger.info("DPO: loading SFT model '%s'.", model_name)

    # Load model with LoRA
    model, tokenizer = load_model(
        model_name=model_name,
        max_seq_length=model_cfg.get("max_seq_length", 2048),
        load_in_4bit=model_cfg.get("load_in_4bit", False),
        lora_rank=lora_cfg.get("rank", 32),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.0),
        target_modules=lora_cfg.get("target_modules"),
        chat_template=model_cfg.get("chat_template", "chatml"),
    )

    eos_token = tokenizer.eos_token
    workspace = dataset_cfg.get("huggingface_workspace", "mlabonne")

    # Load dataset
    if finetuning_type == "sft":
        dataset = load_sft_dataset(
            workspace=workspace,
            dataset_name=dataset_cfg.get("sft_dataset", "llmtwin"),
            supplementary_dataset=dataset_cfg.get(
                "sft_supplementary_dataset", "mlabonne/FineTome-Alpaca-100k"
            ),
            supplementary_samples=dataset_cfg.get("sft_supplementary_samples", 10_000),
            eos_token=eos_token,
            test_size=dataset_cfg.get("test_size", 0.05),
            is_dummy=is_dummy,
        )
    else:
        dataset = load_dpo_dataset(
            workspace=workspace,
            dataset_name=dataset_cfg.get("dpo_dataset", "llmtwin-dpo"),
            eos_token=eos_token,
            test_size=dataset_cfg.get("test_size", 0.05),
            is_dummy=is_dummy,
        )

    # Override training params for DPO
    if finetuning_type == "dpo":
        dpo_cfg = config.get("dpo", {})
        lr = dpo_cfg.get("learning_rate", training_cfg.get("learning_rate", 2e-6))
        epochs = dpo_cfg.get("num_train_epochs", training_cfg.get("num_train_epochs", 1))
    else:
        lr = training_cfg.get("learning_rate", 3e-4)
        epochs = training_cfg.get("num_train_epochs", 3)

    if is_dummy:
        epochs = 1

    report_to = tracking_cfg.get("report_to", "comet_ml")
    output_dir = output_cfg.get("dir", "./output")

    # Train
    if finetuning_type == "sft":
        model = run_sft(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            max_seq_length=model_cfg.get("max_seq_length", 2048),
            output_dir=output_dir,
            learning_rate=lr,
            num_train_epochs=epochs,
            per_device_train_batch_size=training_cfg.get("per_device_train_batch_size", 2),
            gradient_accumulation_steps=training_cfg.get("gradient_accumulation_steps", 8),
            weight_decay=training_cfg.get("weight_decay", 0.01),
            lr_scheduler_type=training_cfg.get("lr_scheduler_type", "linear"),
            warmup_steps=training_cfg.get("warmup_steps", 10),
            optim=training_cfg.get("optim", "adamw_8bit"),
            logging_steps=training_cfg.get("logging_steps", 1),
            report_to=report_to,
            seed=training_cfg.get("seed", 0),
        )
    else:
        dpo_cfg = config.get("dpo", {})
        model = run_dpo(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            max_seq_length=model_cfg.get("max_seq_length", 2048),
            output_dir=output_dir,
            learning_rate=lr,
            num_train_epochs=epochs,
            per_device_train_batch_size=training_cfg.get("per_device_train_batch_size", 2),
            gradient_accumulation_steps=training_cfg.get("gradient_accumulation_steps", 8),
            beta=dpo_cfg.get("beta", 0.5),
            weight_decay=training_cfg.get("weight_decay", 0.01),
            lr_scheduler_type=training_cfg.get("lr_scheduler_type", "linear"),
            warmup_steps=training_cfg.get("warmup_steps", 10),
            optim=training_cfg.get("optim", "adamw_8bit"),
            logging_steps=training_cfg.get("logging_steps", 1),
            report_to=report_to,
            seed=training_cfg.get("seed", 0),
        )

    # Inference validation
    run_inference_check(model, tokenizer)

    # Save and publish
    push_to_hub = output_cfg.get("push_to_hub", False)
    if finetuning_type == "sft":
        repo_id = f"{workspace}/{output_cfg.get('sft_repo_id', 'TwinLlama-3.1-8B')}"
        save_dir = "model_sft"
    else:
        repo_id = f"{workspace}/{output_cfg.get('dpo_repo_id', 'TwinLlama-3.1-8B-DPO')}"
        save_dir = "model_dpo"

    save_model(model, tokenizer, save_dir, push_to_hub=push_to_hub, repo_id=repo_id)
    logger.info("Fine-tuning pipeline completed successfully.")


if __name__ == "__main__":
    main()
