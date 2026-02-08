#!/usr/bin/env python3
"""Launch a fine-tuning job on AWS SageMaker.

Creates a HuggingFace SageMaker estimator with the training script,
dependencies, and hyperparameters, then starts the training job on
a GPU instance (ml.g5.2xlarge by default).

Usage:
    python scripts/launch_sagemaker.py --config config/default.yaml
    python scripts/launch_sagemaker.py --finetuning-type dpo --config config/experiments/dpo_full.yaml
    python scripts/launch_sagemaker.py --help

Required environment variables:
    HUGGINGFACE_ACCESS_TOKEN  - HuggingFace API token
    AWS_ARN_ROLE              - AWS IAM role ARN for SageMaker
    COMET_API_KEY             - (Optional) Comet ML API key for tracking
    COMET_PROJECT_NAME        - (Optional) Comet ML project name
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config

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
        "--instance-type", type=str, default="ml.g5.2xlarge",
        help="SageMaker instance type (default: ml.g5.2xlarge).",
    )
    parser.add_argument(
        "--is-dummy", action="store_true",
        help="Run in dummy mode with reduced dataset.",
    )
    args = parser.parse_args()

    # Validate environment
    hf_token = os.environ.get("HUGGINGFACE_ACCESS_TOKEN")
    aws_role = os.environ.get("AWS_ARN_ROLE")
    if not hf_token:
        logger.error("HUGGINGFACE_ACCESS_TOKEN environment variable is required.")
        sys.exit(1)
    if not aws_role:
        logger.error("AWS_ARN_ROLE environment variable is required.")
        sys.exit(1)

    try:
        from huggingface_hub import HfApi
        from sagemaker.huggingface import HuggingFace
    except ImportError:
        logger.error(
            "SageMaker and huggingface_hub packages are required. "
            "Install with: pip install sagemaker huggingface-hub"
        )
        sys.exit(1)

    config = load_config(args.config)

    finetuning_type = args.finetuning_type or config.get("finetuning_type", "sft")
    is_dummy = args.is_dummy or config.get("is_dummy", False)
    training_cfg = config.get("training", {})
    dataset_cfg = config.get("dataset", {})

    # Get HuggingFace username for model output workspace
    api = HfApi()
    user_info = api.whoami(token=hf_token)
    hf_user = user_info["name"]
    logger.info("Authenticated as HuggingFace user: %s", hf_user)

    # Use DPO-specific overrides if applicable
    if finetuning_type == "dpo":
        dpo_cfg = config.get("dpo", {})
        lr = dpo_cfg.get("learning_rate", training_cfg.get("learning_rate", 2e-6))
        epochs = dpo_cfg.get("num_train_epochs", training_cfg.get("num_train_epochs", 1))
    else:
        lr = training_cfg.get("learning_rate", 3e-4)
        epochs = training_cfg.get("num_train_epochs", 3)

    hyperparameters = {
        "finetuning_type": finetuning_type,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": training_cfg.get("per_device_train_batch_size", 2),
        "learning_rate": lr,
        "dataset_huggingface_workspace": dataset_cfg.get("huggingface_workspace", "mlabonne"),
        "model_output_huggingface_workspace": hf_user,
    }
    if is_dummy:
        hyperparameters["is_dummy"] = True

    # The SageMaker entry point is the standalone finetune script
    finetuning_dir = Path(__file__).resolve().parent.parent / "src" / "training"
    requirements_path = Path(__file__).resolve().parent.parent / "requirements-sagemaker.txt"

    huggingface_estimator = HuggingFace(
        entry_point="sagemaker_entry.py",
        source_dir=str(Path(__file__).resolve().parent.parent),
        instance_type=args.instance_type,
        instance_count=1,
        role=aws_role,
        transformers_version="4.36",
        pytorch_version="2.1",
        py_version="py310",
        hyperparameters=hyperparameters,
        environment={
            "HUGGING_FACE_HUB_TOKEN": hf_token,
            "COMET_API_KEY": os.environ.get("COMET_API_KEY", ""),
            "COMET_PROJECT_NAME": os.environ.get("COMET_PROJECT_NAME", "llm-finetuning"),
        },
    )

    logger.info("Launching SageMaker %s training job on %s...", finetuning_type.upper(), args.instance_type)
    huggingface_estimator.fit()
    logger.info("SageMaker training job submitted.")


if __name__ == "__main__":
    main()
