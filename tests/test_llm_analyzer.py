"""Unit tests for GeminiFeedbackAnalyzer using mocked SDK calls (no API key required)."""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.schemas.feedback import LLMFeedbackSummary
from app.services.evaluation import compute_metrics_with_invalid
from app.services.llm_analyzer import (
    GeminiFeedbackAnalyzer,
    LLMAnalysisError,
    LLMNotConfiguredError,
    sample_reviews_for_summary,
)


class _FakeInteractions:
    def __init__(self, output_text: str = "", should_raise: Exception = None):
        self._output_text = output_text
        self._should_raise = should_raise

    def create(self, **kwargs):
        if self._should_raise is not None:
            raise self._should_raise
        return SimpleNamespace(
            output_text=self._output_text,
            usage=SimpleNamespace(total_input_tokens=120, total_output_tokens=80),
        )


class _FakeClient:
    def __init__(self, output_text: str = "", should_raise: Exception = None):
        self.interactions = _FakeInteractions(output_text=output_text, should_raise=should_raise)


def _settings_with_dummy_key() -> Settings:
    return Settings(LLM_API_KEY="dummy-test-key", LLM_MODEL="gemini-3.5-flash-lite")


def test_sample_reviews_bounds_count_and_length():
    reviews = [f"Review {i} " + ("x" * 600) for i in range(100)]
    sampled = sample_reviews_for_summary(reviews, max_reviews=10, max_chars_per_review=100)
    assert len(sampled) == 10
    assert all(len(txt) <= 100 for _, txt in sampled)


def test_summarize_reviews_validates_pydantic_output():
    valid_json = json.dumps(
        {
            "overall_summary": "Customers praised softness but noted sizing runs small.",
            "positive_themes": ["Soft fabric"],
            "negative_themes": ["Runs small"],
            "suggested_actions": ["Consider updating the size guide."],
            "supporting_examples": [
                {"review_id": "R1", "sentiment": "positive", "excerpt": "Soft fabric feels great"}
            ],
        }
    )
    analyzer = GeminiFeedbackAnalyzer(_settings_with_dummy_key(), client=_FakeClient(valid_json))
    result = analyzer.summarize_reviews(["Soft fabric feels great!", "Runs small in the arms."])
    assert isinstance(result["summary"], LLMFeedbackSummary)
    assert result["reviews_analyzed"] == 2
    assert result["input_tokens"] == 120
    assert result["output_tokens"] == 80
    assert result["evidence_support_rate"] == 1.0


def test_summarize_reviews_raises_on_invalid_json():
    analyzer = GeminiFeedbackAnalyzer(_settings_with_dummy_key(), client=_FakeClient("not valid json"))
    with pytest.raises(LLMAnalysisError, match="Pydantic validation"):
        analyzer.summarize_reviews(["Great item"])


def test_summarize_reviews_handles_api_error():
    analyzer = GeminiFeedbackAnalyzer(
        _settings_with_dummy_key(),
        client=_FakeClient(should_raise=RuntimeError("network timeout")),
    )
    with pytest.raises(LLMAnalysisError, match="network timeout"):
        analyzer.summarize_reviews(["Great item"])


def test_unconfigured_key_raises_not_configured():
    settings = Settings(LLM_API_KEY=None)
    analyzer = GeminiFeedbackAnalyzer(settings)
    with pytest.raises(LLMNotConfiguredError):
        analyzer.summarize_reviews(["Great item"])


def test_classify_sentiment_records_invalid_without_coercing():
    bad_json = json.dumps({"sentiment": "maybe_positive", "brief_reason": "unsure"})
    analyzer = GeminiFeedbackAnalyzer(_settings_with_dummy_key(), client=_FakeClient(bad_json))
    res = analyzer.classify_sentiment("It was okay I guess.")
    assert res["predicted_sentiment"] == "invalid"
    assert res["valid_output"] is False


def test_compute_metrics_with_invalid_counts_invalid_as_error():
    metrics = compute_metrics_with_invalid(
        y_true=["positive", "negative", "neutral"],
        y_pred=["positive", "invalid", "neutral"],
    )
    assert metrics["invalid_predictions"] == 1
    assert metrics["accuracy"] == pytest.approx(2 / 3, abs=0.001)
    assert "invalid" in metrics["matrix_labels"]


def test_pydantic_schema_rejects_bad_sentiment():
    with pytest.raises(ValidationError):
        LLMFeedbackSummary(
            overall_summary="test",
            supporting_examples=[{"review_id": "R1", "sentiment": "unknown", "excerpt": "abc"}],
        )
