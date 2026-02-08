"""Training execution for SFT and DPO fine-tuning stages."""

from src.training.trainer import run_sft, run_dpo

__all__ = ["run_sft", "run_dpo"]
