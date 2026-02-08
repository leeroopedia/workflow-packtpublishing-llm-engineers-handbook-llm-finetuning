"""Tests for configuration loading."""

import os
import tempfile

import pytest
import yaml

from src.utils.config import load_config


def test_load_config_valid():
    """Test loading a valid YAML configuration."""
    config_data = {
        "finetuning_type": "sft",
        "model": {"base_model": "meta-llama/Llama-3.1-8B"},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config_data, f)
        path = f.name

    try:
        config = load_config(path)
        assert config["finetuning_type"] == "sft"
        assert config["model"]["base_model"] == "meta-llama/Llama-3.1-8B"
    finally:
        os.unlink(path)


def test_load_config_missing_file():
    """Test that loading a missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.yaml")
