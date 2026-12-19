"""Evaluation and ML-vs-LLM comparison utilities."""

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.services.classifier import LABELS, SentimentClassifierService
from app.services.llm_analyzer import GeminiFeedbackAnalyzer


def compute_metrics_with_invalid(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str] = LABELS,
) -> Dict[str, Any]:
    """Compute metrics without dropping invalid predictions.

    Any prediction outside ``labels`` (e.g., ``"invalid"`` from an LLM failure)
    counts as an error for accuracy/recall/F1 so invalid outputs are never
    hidden or silently repaired.
    """
    n_total = len(y_true)
    invalid_count = sum(1 for p in y_pred if p not in labels)
    valid_rate = (n_total - invalid_count) / n_total if n_total > 0 else 0.0

    # scikit-learn accepts labels=LABELS so invalid predictions still lower recall/accuracy
    # without adding an artificial class to the macro average denominator.
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_precision = float(
        precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    macro_recall = float(
        recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )

    matrix_labels = labels + (["invalid"] if invalid_count > 0 else [])
    cm = confusion_matrix(y_true, y_pred, labels=matrix_labels).tolist()

    return {
        "n_examples": n_total,
        "invalid_predictions": invalid_count,
        "valid_output_rate": round(valid_rate, 4),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "matrix_labels": matrix_labels,
        "confusion_matrix": cm,
    }


def compare_ml_and_llm(
    texts: List[str],
    y_true: List[str],
    classifier: SentimentClassifierService,
    llm_analyzer: GeminiFeedbackAnalyzer,
) -> Dict[str, Any]:
    """Evaluate ML baseline and LLM classifier on the exact same examples."""
    if len(texts) != len(y_true):
        raise ValueError("texts and y_true must have the same length.")

    ml_preds_obj, ml_total_ms = classifier.predict_batch(texts)
    ml_preds = [p.predicted_sentiment for p in ml_preds_obj]
    ml_avg_ms = ml_total_ms / max(len(texts), 1)

    llm_preds: List[str] = []
    llm_latencies: List[float] = []
    llm_costs: List[float] = []
    row_details: List[Dict[str, Any]] = []

    for text, true_label, ml_obj in zip(texts, y_true, ml_preds_obj):
        llm_res = llm_analyzer.classify_sentiment(text)
        llm_label = llm_res["predicted_sentiment"]
        llm_preds.append(llm_label)
        llm_latencies.append(float(llm_res["latency_ms"]))
        llm_costs.append(float(llm_res["estimated_cost_usd"]))

        row_details.append(
            {
                "text": text[:240] + ("..." if len(text) > 240 else ""),
                "true_label": true_label,
                "ml_prediction": ml_obj.predicted_sentiment,
                "ml_confidence": ml_obj.confidence,
                "llm_prediction": llm_label,
                "llm_reason": llm_res["brief_reason"],
                "llm_valid": llm_res["valid_output"],
                "llm_error": llm_res["error"],
                "ml_correct": ml_obj.predicted_sentiment == true_label,
                "llm_correct": llm_label == true_label,
            }
        )

    ml_metrics = compute_metrics_with_invalid(y_true, ml_preds)
    llm_metrics = compute_metrics_with_invalid(y_true, llm_preds)

    ml_only_correct = sum(1 for r in row_details if r["ml_correct"] and not r["llm_correct"])
    llm_only_correct = sum(1 for r in row_details if r["llm_correct"] and not r["ml_correct"])
    both_correct = sum(1 for r in row_details if r["ml_correct"] and r["llm_correct"])
    both_wrong = sum(1 for r in row_details if not r["ml_correct"] and not r["llm_correct"])

    total_llm_cost = round(float(np.sum(llm_costs)), 6)
    avg_llm_cost = round(float(np.mean(llm_costs)) if llm_costs else 0.0, 6)
    avg_llm_latency = round(float(np.mean(llm_latencies)) if llm_latencies else 0.0, 2)

    return {
        "n_examples": len(texts),
        "ml_model": {
            **ml_metrics,
            "model_version": classifier.model_version,
            "avg_latency_ms": round(ml_avg_ms, 4),
            "total_latency_ms": round(ml_total_ms, 3),
            "estimated_cost_per_prediction_usd": 0.0,
            "total_cost_usd": 0.0,
        },
        "llm_model": {
            **llm_metrics,
            "model_name": llm_analyzer.settings.llm_model,
            "avg_latency_ms": avg_llm_latency,
            "total_latency_ms": round(float(np.sum(llm_latencies)), 2),
            "estimated_cost_per_prediction_usd": avg_llm_cost,
            "total_cost_usd": total_llm_cost,
        },
        "agreement_breakdown": {
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "ml_only_correct": ml_only_correct,
            "llm_only_correct": llm_only_correct,
        },
        "details": row_details,
    }
