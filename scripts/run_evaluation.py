"""Run evaluation comparing ML baseline vs LLM on the same unseen sample.

If LLM_API_KEY is not configured in .env, this script still runs the ML
evaluation on the exact 60-review balanced evaluation set and explicitly marks
the LLM evaluation as ``skipped_no_api_key`` without fabricating any metrics.
"""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.classifier import SentimentClassifierService
from app.services.evaluation import compare_ml_and_llm, compute_metrics_with_invalid
from app.services.llm_analyzer import GeminiFeedbackAnalyzer


def main() -> None:
    settings = get_settings()
    eval_path = settings.data_processed_dir / "manual_eval_sample.csv"
    if not eval_path.exists():
        raise FileNotFoundError(
            f"{eval_path} not found. Run scripts/train_classifier.py first."
        )

    eval_df = pd.read_csv(eval_path)
    texts = eval_df["Review Text"].fillna("").astype(str).tolist()
    labels = eval_df["sentiment"].astype(str).tolist()

    classifier = SentimentClassifierService(settings.classifier_artifact_path)
    if not classifier.load():
        raise FileNotFoundError("Classifier artifact not found. Train it first.")

    if settings.is_llm_configured:
        print(f"LLM API key detected. Running ML vs {settings.llm_model} on {len(texts)} reviews...")
        analyzer = GeminiFeedbackAnalyzer(settings)
        comparison = compare_ml_and_llm(texts, labels, classifier, analyzer)
        comparison["llm_evaluation_status"] = "completed"
        comparison["eval_sample_file"] = str(eval_path.name)
    else:
        print(
            "LLM_API_KEY is not configured in .env. Evaluating ML baseline ONLY on "
            f"{len(texts)} balanced unseen test reviews (no LLM metrics fabricated)."
        )
        preds_obj, total_ms = classifier.predict_batch(texts)
        ml_preds = [p.predicted_sentiment for p in preds_obj]
        ml_metrics = compute_metrics_with_invalid(labels, ml_preds)
        comparison = {
            "llm_evaluation_status": "skipped_no_api_key",
            "status_note": (
                "No LLM_API_KEY was configured when this evaluation ran. "
                "Add a Gemini API key to .env and re-run `python scripts/run_evaluation.py` "
                "to populate actual LLM sentiment metrics, latency, and API cost."
            ),
            "eval_sample_file": str(eval_path.name),
            "n_examples": len(texts),
            "ml_model": {
                **ml_metrics,
                "model_version": classifier.model_version,
                "avg_latency_ms": round(total_ms / max(len(texts), 1), 4),
                "total_latency_ms": round(total_ms, 3),
                "estimated_cost_per_prediction_usd": 0.0,
                "total_cost_usd": 0.0,
            },
            "llm_model": None,
            "agreement_breakdown": None,
            "details": [
                {
                    "text": t[:240] + ("..." if len(t) > 240 else ""),
                    "true_label": y,
                    "ml_prediction": p.predicted_sentiment,
                    "ml_confidence": p.confidence,
                    "ml_correct": p.predicted_sentiment == y,
                    "llm_prediction": None,
                    "llm_correct": None,
                }
                for t, y, p in zip(texts, labels, preds_obj)
            ],
        }

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.comparison_json_path, "w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2)

    print(f"\nSaved comparison report to {settings.comparison_json_path}")
    print(f"ML Baseline (60-review balanced sample): Macro F1 = {comparison['ml_model']['macro_f1']:.4f}, Accuracy = {comparison['ml_model']['accuracy']:.4f}")
    if comparison["llm_model"] is not None:
        print(
            f"LLM ({comparison['llm_model']['model_name']}): "
            f"Macro F1 = {comparison['llm_model']['macro_f1']:.4f}, "
            f"Accuracy = {comparison['llm_model']['accuracy']:.4f}, "
            f"Invalid = {comparison['llm_model']['invalid_predictions']}, "
            f"Total Cost = ${comparison['llm_model']['total_cost_usd']:.6f}"
        )


if __name__ == "__main__":
    main()
