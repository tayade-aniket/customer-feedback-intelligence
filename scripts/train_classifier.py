"""Train and evaluate the TF-IDF + Logistic Regression sentiment classifier.

Workflow (strictly leak-free):
1. Load raw dataset and map star ratings (1-2 negative, 3 neutral, 4-5 positive).
2. Audit data leakage risks (missing texts, exact duplicates, conflicting labels,
   near-duplicate prefixes, label words in text, Clothing ID overlap).
3. Deduplicate by normalized review text BEFORE splitting.
4. Perform stratified 80/20 train/test split AND compare against a group-based
   split by ``Clothing ID`` to check product memorization risk.
5. Run 5-fold stratified cross-validation and ablation ONLY on the training set.
6. Select the best pipeline using CV Macro F1 on the training set.
7. Fit on full training split and evaluate ONCE on the unseen test set.
8. Persist model artifact, splits, evaluation sample, and JSON metrics.
"""

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

# Ensure project root is importable when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.classifier import (
    LABELS,
    SentimentClassifierService,
    build_classifier_pipeline,
    collect_error_examples,
    compute_classification_metrics,
    evaluate_cv,
    get_top_terms_per_class,
)
from app.services.preprocessing import clean_text
from app.utils.validation import load_csv_safely, rating_to_sentiment


LABEL_LEAK_PATTERNS = re.compile(
    r"\b(1 star|2 star|3 star|4 star|5 star|one star|two star|three star|four star|five star|"
    r"rating\s*:|rated\s+\d|stars?\s+out of)\b",
    re.IGNORECASE,
)


def run_leakage_audit(df: pd.DataFrame) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Inspect the raw dataset for common NLP data leakage risks."""
    total_raw_rows = len(df)
    missing_text = int(df["Review Text"].isna().sum())
    missing_rating = int(df["Rating"].isna().sum())

    work = df.dropna(subset=["Review Text", "Rating"]).copy()
    work["Review Text"] = work["Review Text"].astype(str).str.strip()
    work = work[work["Review Text"] != ""].copy()
    work["sentiment"] = work["Rating"].apply(rating_to_sentiment)
    work = work.dropna(subset=["sentiment"]).copy()
    work["norm_text"] = work["Review Text"].str.lower().str.replace(r"\s+", " ", regex=True)

    exact_duplicate_rows = int(work["norm_text"].duplicated().sum())
    # Duplicate groups with conflicting sentiment labels
    label_nunique = work.groupby("norm_text")["sentiment"].nunique()
    conflicting_dup_texts = int((label_nunique > 1).sum())

    # Near-duplicate check: identical first 60 normalized characters after dedup
    dedup = work.drop_duplicates(subset=["norm_text"], keep=False).copy()
    # Keep consistent duplicates (1 copy) so we only drop conflicting ones
    non_conflicting_keys = set(label_nunique[label_nunique == 1].index)
    dedup_clean = (
        work[work["norm_text"].isin(non_conflicting_keys)]
        .drop_duplicates(subset=["norm_text"], keep="first")
        .copy()
    )

    prefixes = dedup_clean["norm_text"].str[:60]
    prefix_dup_rows = int(prefixes.duplicated().sum())

    # Count reviews that explicitly mention star ratings inside text
    explicit_star_mentions = int(
        dedup_clean["Review Text"].apply(lambda t: bool(LABEL_LEAK_PATTERNS.search(t))).sum()
    )

    # Check how often Clothing ID would overlap in a naive random 80/20 split
    train_idx, test_idx = train_test_split(
        dedup_clean.index,
        test_size=0.2,
        stratify=dedup_clean["sentiment"],
        random_state=42,
    )
    train_ids = set(dedup_clean.loc[train_idx, "Clothing ID"].dropna().unique())
    test_ids = set(dedup_clean.loc[test_idx, "Clothing ID"].dropna().unique())
    overlapping_ids = len(train_ids & test_ids)

    # Same check on raw (non-deduplicated) dataset to quantify why dedup matters
    raw_train_idx, raw_test_idx = train_test_split(
        work.index,
        test_size=0.2,
        stratify=work["sentiment"],
        random_state=42,
    )
    raw_train_texts = set(work.loc[raw_train_idx, "norm_text"])
    raw_test_texts = work.loc[raw_test_idx, "norm_text"]
    leaked_dup_in_naive_test = int(raw_test_texts.isin(raw_train_texts).sum())

    return {
        "total_raw_rows": total_raw_rows,
        "missing_review_text_rows": missing_text,
        "missing_rating_rows": missing_rating,
        "usable_rows_before_dedup": len(work),
        "exact_duplicate_text_rows": exact_duplicate_rows,
        "conflicting_label_duplicate_texts": conflicting_dup_texts,
        "leaked_exact_duplicates_in_naive_split_test": leaked_dup_in_naive_test,
        "rows_after_dedup_and_conflict_removal": len(dedup_clean),
        "near_duplicate_60char_prefix_rows": prefix_dup_rows,
        "explicit_star_rating_mentions_in_text": explicit_star_mentions,
        "explicit_star_rating_mention_pct": round(
            explicit_star_mentions / max(len(dedup_clean), 1) * 100.0, 2
        ),
        "unique_clothing_ids": int(dedup_clean["Clothing ID"].nunique()),
        "overlapping_clothing_ids_stratified_split": overlapping_ids,
        "test_clothing_id_overlap_pct": round(
            overlapping_ids / max(len(test_ids), 1) * 100.0, 2
        ),
        "has_timestamp_column": False,
        "excluded_target_derived_columns": ["Rating", "Recommended IND"],
    }, dedup_clean


def main() -> None:
    settings = get_settings()
    settings.data_processed_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw dataset from {settings.default_dataset_path}...")
    raw_df = load_csv_safely(settings.default_dataset_path)

    print("Running data leakage audit...")
    audit, clean_df = run_leakage_audit(raw_df)
    audit_path = settings.reports_dir / "leakage_audit.json"
    with open(audit_path, "w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    print(f"Saved leakage audit to {audit_path}")

    # Rename/select clean columns; strictly exclude Rating & Recommended IND from features
    cols_to_keep = ["Clothing ID", "Review Text", "sentiment", "Division Name", "Department Name", "Class Name"]
    existing_cols = [c for c in cols_to_keep if c in clean_df.columns]
    clean_df = clean_df[existing_cols].reset_index(drop=True)

    # Stratified 80/20 split AFTER deduplication
    train_df, test_df = train_test_split(
        clean_df,
        test_size=0.2,
        stratify=clean_df["sentiment"],
        random_state=settings.random_seed,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_path = settings.data_processed_dir / "train.csv"
    test_path = settings.data_processed_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    # Also build a balanced 60-row evaluation sample from the UNSEEN test set
    # for consistent ML vs LLM comparison (20 per class).
    eval_parts = []
    for lbl in LABELS:
        subset = test_df[test_df["sentiment"] == lbl]
        sample_n = min(20, len(subset))
        eval_parts.append(subset.sample(n=sample_n, random_state=settings.random_seed))
    eval_sample_df = pd.concat(eval_parts, ignore_index=True)
    eval_sample_df["eval_id"] = [f"EVAL_{i + 1:03d}" for i in range(len(eval_sample_df))]
    eval_sample_path = settings.data_processed_dir / "manual_eval_sample.csv"
    eval_sample_df.to_csv(eval_sample_path, index=False)

    X_train = train_df["Review Text"].tolist()
    y_train = train_df["sentiment"].tolist()
    X_test = test_df["Review Text"].tolist()
    y_test = test_df["sentiment"].tolist()

    # Cross-validation ablation ONLY on training data (test set remains untouched).
    experiments = [
        {
            "name": "unigram_keep_punct_default_weight",
            "remove_punctuation": False,
            "ngram_range": (1, 1),
            "class_weight": None,
            "c_value": 1.0,
        },
        {
            "name": "bigram_keep_punct_default_weight",
            "remove_punctuation": False,
            "ngram_range": (1, 2),
            "class_weight": None,
            "c_value": 1.0,
        },
        {
            "name": "bigram_keep_punct_balanced",
            "remove_punctuation": False,
            "ngram_range": (1, 2),
            "class_weight": "balanced",
            "c_value": 1.0,
        },
        {
            "name": "bigram_strip_punct_balanced",
            "remove_punctuation": True,
            "ngram_range": (1, 2),
            "class_weight": "balanced",
            "c_value": 1.0,
        },
        {
            "name": "bigram_keep_punct_balanced_c05",
            "remove_punctuation": False,
            "ngram_range": (1, 2),
            "class_weight": "balanced",
            "c_value": 0.5,
        },
    ]

    print("Running 5-fold stratified CV ablation on training set only...")
    cv_results: List[Dict[str, Any]] = []
    best_exp = None
    best_score = -1.0

    for exp in experiments:
        pipe = build_classifier_pipeline(
            remove_punctuation=exp["remove_punctuation"],
            ngram_range=exp["ngram_range"],
            class_weight=exp["class_weight"],
            c_value=exp["c_value"],
            random_state=settings.random_seed,
        )
        cv_score = evaluate_cv(pipe, X_train, y_train, n_splits=5, random_state=settings.random_seed)
        row = {
            "name": exp["name"],
            "remove_punctuation": exp["remove_punctuation"],
            "ngram_range": list(exp["ngram_range"]),
            "class_weight": exp["class_weight"] or "none",
            "c_value": exp["c_value"],
            **cv_score,
        }
        cv_results.append(row)
        print(
            f"  {exp['name']}: CV Macro F1 = {cv_score['cv_macro_f1_mean']:.4f} "
            f"(+/- {cv_score['cv_macro_f1_std']:.4f})"
        )
        if cv_score["cv_macro_f1_mean"] > best_score:
            best_score = cv_score["cv_macro_f1_mean"]
            best_exp = exp

    assert best_exp is not None
    print(f"\nSelected best configuration from CV: {best_exp['name']} (Macro F1 = {best_score:.4f})")

    # Fit winning pipeline on full training data and evaluate ONCE on unseen test set.
    final_pipeline = build_classifier_pipeline(
        remove_punctuation=best_exp["remove_punctuation"],
        ngram_range=best_exp["ngram_range"],
        class_weight=best_exp["class_weight"],
        c_value=best_exp["c_value"],
        random_state=settings.random_seed,
    )
    train_start = time.perf_counter()
    final_pipeline.fit(X_train, y_train)
    train_duration_s = round(time.perf_counter() - train_start, 3)

    infer_start = time.perf_counter()
    y_pred = final_pipeline.predict(X_test)
    prob_matrix = final_pipeline.predict_proba(X_test)
    infer_total_ms = (time.perf_counter() - infer_start) * 1000.0
    avg_latency_ms = round(infer_total_ms / max(len(X_test), 1), 4)

    test_metrics = compute_classification_metrics(y_test, y_pred.tolist())

    # Compare against GroupShuffleSplit by Clothing ID to check product memorization risk
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=settings.random_seed)
    g_train_idx, g_test_idx = next(gss.split(clean_df, clean_df["sentiment"], groups=clean_df["Clothing ID"]))
    g_pipe = build_classifier_pipeline(
        remove_punctuation=best_exp["remove_punctuation"],
        ngram_range=best_exp["ngram_range"],
        class_weight=best_exp["class_weight"],
        c_value=best_exp["c_value"],
        random_state=settings.random_seed,
    )
    g_pipe.fit(
        clean_df.iloc[g_train_idx]["Review Text"].tolist(),
        clean_df.iloc[g_train_idx]["sentiment"].tolist(),
    )
    g_pred = g_pipe.predict(clean_df.iloc[g_test_idx]["Review Text"].tolist())
    group_metrics = compute_classification_metrics(
        clean_df.iloc[g_test_idx]["sentiment"].tolist(), g_pred.tolist()
    )

    top_terms = get_top_terms_per_class(final_pipeline, top_n=12)
    error_examples = collect_error_examples(
        texts=X_test,
        y_true=y_test,
        y_pred=y_pred.tolist(),
        prob_matrix=prob_matrix,
        classes=[str(c) for c in final_pipeline.classes_],
        max_examples=15,
    )

    model_version = f"tfidf-logreg-{best_exp['name']}"
    metrics_payload = {
        "model_version": model_version,
        "selected_config": {
            "name": best_exp["name"],
            "remove_punctuation": best_exp["remove_punctuation"],
            "ngram_range": list(best_exp["ngram_range"]),
            "class_weight": best_exp["class_weight"] or "none",
            "c_value": best_exp["c_value"],
            "max_features": 25000,
            "min_df": 2,
            "stop_words": None,
            "random_seed": settings.random_seed,
        },
        "dataset_split": {
            "total_deduplicated_rows": len(clean_df),
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_distribution": {str(k): int(v) for k, v in train_df["sentiment"].value_counts().items()},
            "test_distribution": {str(k): int(v) for k, v in test_df["sentiment"].value_counts().items()},
            "manual_eval_sample_rows": len(eval_sample_df),
        },
        "cv_ablation_results": cv_results,
        "test_metrics": test_metrics,
        "group_split_check": {
            "group_column": "Clothing ID",
            "train_rows": int(len(g_train_idx)),
            "test_rows": int(len(g_test_idx)),
            "accuracy": group_metrics["accuracy"],
            "macro_f1": group_metrics["macro_f1"],
            "weighted_f1": group_metrics["weighted_f1"],
        },
        "performance": {
            "training_time_seconds": train_duration_s,
            "test_inference_total_ms": round(infer_total_ms, 2),
            "avg_inference_latency_ms": avg_latency_ms,
        },
        "top_terms_per_class": top_terms,
        "error_examples": error_examples,
    }

    service = SentimentClassifierService(settings.classifier_artifact_path)
    service.save(final_pipeline, model_version=model_version, metadata=metrics_payload)

    with open(settings.metrics_json_path, "w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)

    print("\n=== Test Set Results (Unseen Deduplicated Split) ===")
    print(f"Accuracy:        {test_metrics['accuracy']:.4f}")
    print(f"Macro Precision: {test_metrics['macro_precision']:.4f}")
    print(f"Macro Recall:    {test_metrics['macro_recall']:.4f}")
    print(f"Macro F1:        {test_metrics['macro_f1']:.4f}")
    print(f"Weighted F1:     {test_metrics['weighted_f1']:.4f}")
    print(f"Avg latency/row: {avg_latency_ms:.4f} ms")
    print(f"\nGroup Split Check (by Clothing ID) Macro F1: {group_metrics['macro_f1']:.4f}")
    print(f"Model saved to:   {settings.classifier_artifact_path}")
    print(f"Metrics saved to: {settings.metrics_json_path}")


if __name__ == "__main__":
    main()
