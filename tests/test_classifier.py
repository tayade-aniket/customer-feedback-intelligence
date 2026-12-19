"""Unit tests for the TF-IDF + Logistic Regression sentiment classifier."""

from pathlib import Path

import pytest

from app.services.classifier import (
    LABELS,
    SentimentClassifierService,
    build_classifier_pipeline,
    compute_classification_metrics,
)


def _tiny_training_data():
    texts = [
        "terrible quality broke immediately",
        "awful fit hated the fabric",
        "very disappointed waste of money",
        "horrible stitching never buy again",
        "poor material returned right away",
        "okay dress nothing special average",
        "it fits fine decent for the price",
        "neither great nor terrible just okay",
        "mixed feelings about the color",
        "average shirt works okay",
        "love this dress so soft and comfortable",
        "amazing quality fits perfectly",
        "absolutely wonderful received compliments",
        "great fabric fast shipping super happy",
        "fantastic purchase would buy again",
    ]
    labels = ["negative"] * 5 + ["neutral"] * 5 + ["positive"] * 5
    return texts, labels


def test_pipeline_train_save_load_and_predict(tmp_path: Path):
    texts, labels = _tiny_training_data()
    pipeline = build_classifier_pipeline(min_df=1, max_features=500, random_state=42)
    pipeline.fit(texts, labels)

    model_path = tmp_path / "model.joblib"
    service = SentimentClassifierService(model_path)
    service.save(pipeline, model_version="test-v1", metadata={"note": "unit test"})

    reloaded = SentimentClassifierService(model_path)
    assert reloaded.load() is True
    assert reloaded.is_loaded is True
    assert reloaded.model_version == "test-v1"

    pred = reloaded.predict_one("love this amazing soft dress")
    assert pred.predicted_sentiment in LABELS
    assert pytest.approx(sum(pred.probabilities.values()), abs=0.01) == 1.0
    assert 0.0 <= pred.confidence <= 1.0
    assert pred.latency_ms >= 0.0


def test_batch_prediction_returns_matching_count():
    texts, labels = _tiny_training_data()
    pipeline = build_classifier_pipeline(min_df=1, random_state=42)
    pipeline.fit(texts, labels)

    service = SentimentClassifierService(Path("unused.joblib"))
    service.pipeline = pipeline
    service.model_version = "test-v1"
    service.classes = [str(c) for c in pipeline.classes_]

    results, total_ms = service.predict_batch(["awful waste", "fantastic quality"])
    assert len(results) == 2
    assert total_ms >= 0.0
    assert results[0].predicted_sentiment == "negative"
    assert results[1].predicted_sentiment == "positive"


def test_predict_before_loading_raises():
    service = SentimentClassifierService(Path("nonexistent_model.joblib"))
    assert service.load() is False
    with pytest.raises(RuntimeError, match="not loaded"):
        service.predict_one("hello world")


def test_compute_classification_metrics_keys():
    y_true = ["positive", "negative", "neutral", "positive"]
    y_pred = ["positive", "negative", "positive", "positive"]
    metrics = compute_classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 0.75
    assert "macro_f1" in metrics
    assert "weighted_f1" in metrics
    assert len(metrics["confusion_matrix"]) == 3
