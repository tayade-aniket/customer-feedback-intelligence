"""Unit tests for text preprocessing and CSV validation helpers."""

import pandas as pd
import pytest

from app.services.preprocessing import clean_text, clean_text_batch
from app.utils.validation import normalize_sentiment_label, rating_to_sentiment, validate_dataset


def test_clean_text_basic_normalization():
    raw = "  GREAT   Product!! Visit https://example.com <br> Don't miss it. "
    assert clean_text(raw, remove_punctuation=False) == "great product!! visit don't miss it."


def test_clean_text_remove_punctuation_keeps_contractions():
    raw = "Wasn't impressed... fabric felt cheap!"
    assert clean_text(raw, remove_punctuation=True) == "wasn't impressed fabric felt cheap"


def test_clean_text_handles_missing_and_non_string():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text(12345) == "12345"


def test_clean_text_batch_preserves_length():
    result = clean_text_batch(["Hello!", None, "Not good."], remove_punctuation=False)
    assert result == ["hello!", "", "not good."]


def test_rating_to_sentiment_mapping():
    assert rating_to_sentiment(1) == "negative"
    assert rating_to_sentiment(2) == "negative"
    assert rating_to_sentiment(3) == "neutral"
    assert rating_to_sentiment(4) == "positive"
    assert rating_to_sentiment(5) == "positive"
    assert rating_to_sentiment(0) is None
    assert rating_to_sentiment(6) is None
    assert rating_to_sentiment("invalid") is None


def test_normalize_sentiment_label():
    assert normalize_sentiment_label("Positive") == "positive"
    assert normalize_sentiment_label("NEG") == "negative"
    assert normalize_sentiment_label("3") == "neutral"
    assert normalize_sentiment_label("unknown") is None


def test_validate_dataset_reports_missing_duplicates_and_invalid_labels():
    df = pd.DataFrame(
        {
            "comment": ["Love it!", "love it!", None, "   ", "Okay item", "Awful fit"],
            "score": [5, 5, 4, 2, 3, "bad_value"],
        }
    )
    cleaned, summary = validate_dataset(df, text_column="comment", label_column="score", filename="sample.csv")
    assert summary.total_rows == 6
    assert summary.missing_text_rows == 1
    assert summary.empty_or_whitespace_rows == 1
    assert summary.valid_rows == 4
    assert summary.duplicate_exact_text_rows == 1
    assert summary.invalid_label_rows == 1
    assert len(cleaned) == 4


def test_validate_dataset_missing_column_raises():
    df = pd.DataFrame({"text": ["hello"]})
    with pytest.raises(ValueError, match="not found"):
        validate_dataset(df, text_column="does_not_exist")
