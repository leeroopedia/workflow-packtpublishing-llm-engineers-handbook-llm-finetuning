"""Tests for prompt templates."""

from src.data.templates import ALPACA_TEMPLATE


def test_alpaca_template_format():
    """Test that the Alpaca template formats correctly."""
    result = ALPACA_TEMPLATE.format("What is 2+2?", "4")
    assert "### Instruction:" in result
    assert "What is 2+2?" in result
    assert "### Response:" in result
    assert "4" in result


def test_alpaca_template_empty_response():
    """Test Alpaca template with empty response for DPO prompt formatting."""
    result = ALPACA_TEMPLATE.format("Explain fine-tuning.", "")
    assert "### Instruction:" in result
    assert "Explain fine-tuning." in result
    assert result.endswith("### Response:\n")
