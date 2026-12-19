"""Run TF-IDF + NMF topic discovery strictly on the training reviews.

Fitting only on ``data/processed/train.csv`` ensures held-out evaluation data
does not leak into unsupervised vocabulary or topic components.
"""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.topic_model import TopicModelService, fit_nmf_topics


def main() -> None:
    settings = get_settings()
    train_path = settings.data_processed_dir / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run scripts/train_classifier.py first."
        )

    train_df = pd.read_csv(train_path)
    texts = train_df["Review Text"].fillna("").astype(str).tolist()
    print(f"Loaded {len(texts)} training reviews for topic analysis.")

    # Compare topic counts for interpretability, coherence, and redundancy.
    candidate_k = [6, 8, 10]
    comparison = []
    fitted_by_k = {}

    for k in candidate_k:
        print(f"Fitting NMF with n_topics={k}...")
        fitted = fit_nmf_topics(
            texts=texts,
            n_topics=k,
            random_state=settings.random_seed,
        )
        summary = fitted["summary"]
        comparison.append(
            {
                "n_topics": k,
                "mean_umass_coherence": summary["mean_umass_coherence"],
                "mean_pairwise_jaccard": summary["redundancy"]["mean_pairwise_jaccard"],
                "max_pairwise_jaccard": summary["redundancy"]["max_pairwise_jaccard"],
                "reconstruction_error": summary["reconstruction_error"],
            }
        )
        fitted_by_k[k] = fitted
        print(
            f"  k={k}: coherence={summary['mean_umass_coherence']:.4f}, "
            f"mean_jaccard={summary['redundancy']['mean_pairwise_jaccard']:.4f}, "
            f"max_jaccard={summary['redundancy']['max_pairwise_jaccard']:.4f}"
        )

    # Choose k=8 as balanced granularity for human inspection (documented clearly).
    chosen_k = 8
    selected_fitted = fitted_by_k[chosen_k]
    selected_fitted["summary"]["topic_count_comparison"] = comparison
    selected_fitted["summary"]["selection_note"] = (
        f"Selected k={chosen_k} topics to balance distinct theme coverage against "
        "term redundancy and human readability."
    )

    service = TopicModelService(settings.topic_model_artifact_path)
    service.save(selected_fitted)

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.topic_report_json_path, "w", encoding="utf-8") as handle:
        json.dump(selected_fitted["summary"], handle, indent=2)

    print(f"\nSaved topic model to {settings.topic_model_artifact_path}")
    print(f"Saved topic summary to {settings.topic_report_json_path}\n")
    for topic in selected_fitted["summary"]["topics"]:
        print(
            f"Topic {topic['topic_id']} [{topic['share_pct']}% | {topic['document_count']} docs | "
            f"UMass={topic['umass_coherence']}]: {', '.join(topic['top_terms'][:7])}"
        )


if __name__ == "__main__":
    main()
