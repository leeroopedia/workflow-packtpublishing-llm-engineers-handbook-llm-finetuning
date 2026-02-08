# LLM Fine-Tuning: SFT + DPO for Llama 3.1

> Fine-tune Llama-3.1-8B into a personalized "LLM Twin" using supervised fine-tuning (SFT) followed by direct preference optimization (DPO) with QLoRA.

## Overview

### What is this?

This workflow takes a base Llama-3.1-8B language model and fine-tunes it in two stages to create a personalized assistant. First, it teaches the model to follow instructions using your custom dataset. Then, it aligns the model's outputs with human preferences so it produces responses in the style and quality you want.

### Why use this?

Training a large language model from scratch is prohibitively expensive. This workflow uses parameter-efficient techniques (QLoRA) that reduce memory requirements from ~16GB to ~4GB, making it possible to fine-tune an 8-billion parameter model on a single consumer GPU. The two-stage approach (SFT then DPO) produces models that both follow instructions well and generate preferred-style outputs.

### When to use this?

Use this workflow when you have:
- An instruction dataset (question-answer pairs) for your domain
- A preference dataset (prompt with chosen/rejected responses) for alignment
- Access to a GPU with at least 24GB VRAM (or an AWS account for SageMaker)

**Example use cases:**
- Building a domain-specific assistant trained on your organization's knowledge base
- Creating a writing assistant that matches a particular author's style
- Fine-tuning a customer support model aligned with your quality standards

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with 24GB+ VRAM (e.g., NVIDIA A10G, RTX 4090)
- HuggingFace account with access to [Llama 3.1](https://huggingface.co/meta-llama/Llama-3.1-8B)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-packtpublishing-llm-engineers-handbook-llm-finetuning.git
cd workflow-packtpublishing-llm-engineers-handbook-llm-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run SFT in dummy mode (small dataset, 1 epoch) for quick testing
python scripts/run_finetuning.py --config config/default.yaml

# Run full SFT training
python scripts/run_finetuning.py --config config/experiments/sft_full.yaml

# Run DPO after SFT completes
python scripts/run_finetuning.py --config config/experiments/dpo_full.yaml
```

---

## Project Structure

```
workflow-packtpublishing-llm-engineers-handbook-llm-finetuning/
├── README.md
├── requirements.txt                 # Local development dependencies
├── requirements-sagemaker.txt       # Pinned deps for SageMaker container
├── .gitignore
├── config/
│   ├── default.yaml                 # Default config (dummy mode)
│   └── experiments/
│       ├── sft_full.yaml            # Full SFT training config
│       └── dpo_full.yaml            # Full DPO training config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py               # Dataset loading for SFT and DPO
│   │   └── templates.py             # Alpaca prompt template
│   ├── models/
│   │   ├── __init__.py
│   │   └── model_loader.py          # Model loading + LoRA injection
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py               # SFT and DPO training loops
│   └── utils/
│       ├── __init__.py
│       ├── config.py                # YAML config loader
│       ├── inference.py             # Post-training inference check
│       └── saver.py                 # Model merging and publishing
├── scripts/
│   ├── run_finetuning.py            # Local training entry point
│   ├── launch_sagemaker.py          # SageMaker job launcher
│   └── sagemaker_entry.py           # SageMaker container entry point
└── tests/
    ├── __init__.py
    ├── test_config.py               # Config loading tests
    └── test_templates.py            # Template formatting tests
```

**Why this structure?** The repository follows standard ML training project conventions. `src/` separates concerns into data loading, model setup, training logic, and utilities. `config/` externalizes all hyperparameters as YAML for reproducible experiments. `scripts/` provides clear entry points for both local and cloud (SageMaker) execution. This makes it straightforward to add new experiment configs or swap training components.

---

## Configuration

All hyperparameters are managed via YAML config files in `config/`. The default config runs in dummy mode (400 samples, 1 epoch) for fast iteration.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `finetuning_type` | Training stage: `sft` or `dpo` | `sft` |
| `model.base_model` | HuggingFace model ID to fine-tune | `meta-llama/Llama-3.1-8B` |
| `model.max_seq_length` | Maximum token sequence length | `2048` |
| `model.load_in_4bit` | Enable 4-bit quantization | `false` |
| `lora.rank` | LoRA decomposition rank | `32` |
| `lora.alpha` | LoRA scaling factor | `32` |
| `lora.target_modules` | Layers to apply LoRA to | All attention + MLP projections |
| `training.learning_rate` | Peak learning rate (SFT) | `3e-4` |
| `training.num_train_epochs` | Number of training epochs (SFT) | `3` |
| `training.per_device_train_batch_size` | Batch size per GPU | `2` |
| `training.gradient_accumulation_steps` | Steps before gradient update | `8` |
| `dpo.beta` | DPO divergence penalty | `0.5` |
| `dpo.learning_rate` | Peak learning rate (DPO) | `2e-6` |
| `dataset.huggingface_workspace` | HuggingFace workspace for datasets | `mlabonne` |
| `is_dummy` | Use small dataset for testing | `true` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Supervised Fine-Tuning (SFT)

SFT adapts the base Llama model to follow instructions. It combines your custom dataset with a public instruction dataset (FineTome-Alpaca-100k) and trains using the Alpaca prompt template.

```bash
# Test with dummy mode first
python scripts/run_finetuning.py --config config/default.yaml --is-dummy

# Full training
python scripts/run_finetuning.py --config config/experiments/sft_full.yaml
```

The SFT model is saved as `TwinLlama-3.1-8B` on HuggingFace Hub.

#### 2. Direct Preference Optimization (DPO)

DPO aligns the SFT model with human preferences using chosen/rejected response pairs. Run this **after** SFT completes.

```bash
python scripts/run_finetuning.py --config config/experiments/dpo_full.yaml
```

The DPO model is saved as `TwinLlama-3.1-8B-DPO` on HuggingFace Hub.

#### 3. Running on AWS SageMaker

For cloud training on GPU instances:

```bash
export HUGGINGFACE_ACCESS_TOKEN="your-token"
export AWS_ARN_ROLE="arn:aws:iam::role/your-sagemaker-role"
export COMET_API_KEY="your-comet-key"        # optional

# Launch SFT on SageMaker
python scripts/launch_sagemaker.py --config config/experiments/sft_full.yaml

# Launch DPO on SageMaker
python scripts/launch_sagemaker.py --config config/experiments/dpo_full.yaml --finetuning-type dpo
```

### Training Pipeline

The workflow follows seven sequential steps:

1. **SageMaker Job Configuration** (cloud only) - Configures and launches the training container
2. **Model Loading** - Loads Llama-3.1-8B with optional 4-bit quantization via Unsloth
3. **LoRA Injection** - Adds low-rank adapters to attention and MLP layers (~1% of parameters)
4. **Dataset Preparation** - Loads from HuggingFace Hub, formats with Alpaca template, splits train/test
5. **Training Execution** - Runs SFTTrainer or DPOTrainer with 8-bit AdamW and linear LR scheduling
6. **Inference Validation** - Generates a sample response to verify model quality
7. **Model Saving** - Merges LoRA weights into base model at 16-bit and pushes to HuggingFace Hub

### Advanced Options

```bash
# Override finetuning type from CLI
python scripts/run_finetuning.py --config config/default.yaml --finetuning-type dpo

# Force dummy mode regardless of config
python scripts/run_finetuning.py --config config/experiments/sft_full.yaml --is-dummy

# Use a different SageMaker instance
python scripts/launch_sagemaker.py --config config/default.yaml --instance-type ml.g5.4xlarge
```

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `HUGGINGFACE_ACCESS_TOKEN` | HuggingFace API token | Yes (SageMaker) |
| `AWS_ARN_ROLE` | SageMaker execution role ARN | Yes (SageMaker) |
| `COMET_API_KEY` | Comet ML experiment tracking key | No |
| `COMET_PROJECT_NAME` | Comet ML project name | No |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all public function signatures. Docstrings follow the Google style (Args, Returns, Raises sections).

---

## References

- [LLM Engineers Handbook](https://github.com/PacktPublishing/LLM-Engineers-Handbook) - Original source repository
- [Unsloth Documentation](https://docs.unsloth.ai) - Memory-efficient fine-tuning library
- [TRL Documentation](https://huggingface.co/docs/trl) - Transformer Reinforcement Learning library
- [AWS SageMaker Training](https://docs.aws.amazon.com/sagemaker/) - Cloud training infrastructure
- [LoRA Paper](https://arxiv.org/abs/2106.09685) - Low-Rank Adaptation of Large Language Models
- [DPO Paper](https://arxiv.org/abs/2305.18290) - Direct Preference Optimization

---

## License

This project is based on the [LLM Engineers Handbook](https://github.com/PacktPublishing/LLM-Engineers-Handbook) by Packt Publishing. Please refer to the original repository for license terms.
