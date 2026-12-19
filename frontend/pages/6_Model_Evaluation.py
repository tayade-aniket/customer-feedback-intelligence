"""Page 6: Model Evaluation, Error Analysis & ML vs LLM Comparison."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui_helpers import (
    apply_page_style,
    load_json_report,
    render_badge,
    render_kpi_card,
    render_sidebar_status,
)


st.set_page_config(page_title="Model Evaluation | Customer Feedback Intelligence", page_icon="📈", layout="wide")
apply_page_style()
render_sidebar_status()

st.title("Model Evaluation & Comparison")
render_badge("Reproducible Held-Out Test Results", "ml")

metrics = load_json_report("metrics.json")
audit = load_json_report("leakage_audit.json")
comp = load_json_report("ml_vs_llm_comparison.json")

if not metrics:
    st.warning("No evaluation report found. Run `python scripts/train_classifier.py` first.")
    st.stop()

tm = metrics["test_metrics"]
perf = metrics["performance"]

st.subheader("1. TF-IDF + Logistic Regression (Unseen Deduplicated Test Set)")
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    render_kpi_card("Macro F1", f"{tm['macro_f1']:.4f}", "Primary imbalanced metric")
with c2:
    render_kpi_card("Weighted F1", f"{tm['weighted_f1']:.4f}")
with c3:
    render_kpi_card("Accuracy", f"{tm['accuracy']:.4f}", "Do not rely on alone")
with c4:
    render_kpi_card("Macro Precision", f"{tm['macro_precision']:.4f}")
with c5:
    render_kpi_card("Macro Recall", f"{tm['macro_recall']:.4f}")

st.caption(
    f"Selected model: `{metrics['model_version']}` · Training time: **{perf['training_time_seconds']}s** · "
    f"Avg inference latency: **{perf['avg_inference_latency_ms']:.4f} ms/review** · "
    f"Test rows: **{metrics['dataset_split']['test_rows']:,}**"
)

col_cm, col_cls = st.columns([1.05, 1.2])
with col_cm:
    st.markdown("**Confusion Matrix (Unseen Test Set)**")
    cm = np.array(tm["confusion_matrix"])
    labels = tm["labels"]
    fig_cm = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicted Label", "y": "True Label", "color": "Count"},
    )
    fig_cm.update_layout(height=340, margin=dict(t=15, b=15, l=15, r=15))
    st.plotly_chart(fig_cm, use_container_width=True)

with col_cls:
    st.markdown("**Per-Class Classification Report**")
    rep_rows = []
    rep = tm["classification_report"]
    for lbl in labels:
        r = rep.get(lbl, {})
        rep_rows.append(
            {
                "Class": lbl,
                "Precision": round(r.get("precision", 0.0), 4),
                "Recall": round(r.get("recall", 0.0), 4),
                "F1-Score": round(r.get("f1-score", 0.0), 4),
                "Support": int(r.get("support", 0)),
            }
        )
    st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

    gcheck = metrics.get("group_split_check", {})
    if gcheck:
        st.markdown(
            f"**Group-Based Split Sanity Check (`{gcheck['group_column']}` unseen in test):**  \n"
            f"Macro F1 = **{gcheck['macro_f1']:.4f}** | Accuracy = **{gcheck['accuracy']:.4f}** "
            f"(test rows: {gcheck['test_rows']:,})"
        )

st.divider()
st.subheader("2. Training Cross-Validation Ablation (5-Fold Stratified)")
cv_df = pd.DataFrame(metrics.get("cv_ablation_results", []))
if not cv_df.empty:
    st.dataframe(cv_df, use_container_width=True, hide_index=True)
    st.caption(
        "Model selection used CV Macro F1 strictly on the training set. "
        "The held-out test set was evaluated only once at the end."
    )

if audit:
    st.divider()
    st.subheader("3. Data Leakage Audit Highlights")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        render_kpi_card("Exact Duplicates", f"{audit['exact_duplicate_text_rows']:,}", "Removed before splitting")
    with a2:
        render_kpi_card(
            "Conflicting Dups",
            f"{audit['conflicting_label_duplicate_texts']:,}",
            "Identical text, different ratings",
        )
    with a3:
        render_kpi_card(
            "Naive Split Leakage",
            f"{audit['leaked_exact_duplicates_in_naive_split_test']:,}",
            "Test rows duplicated in train",
        )
    with a4:
        render_kpi_card(
            "Star Mentions",
            f"{audit['explicit_star_rating_mention_pct']}%",
            f"{audit['explicit_star_rating_mentions_in_text']} reviews mention stars",
        )

st.divider()
st.subheader("4. ML vs LLM Comparison (Balanced 60-Review Unseen Sample)")
if comp:
    ml_c = comp["ml_model"]
    llm_c = comp.get("llm_model")
    if llm_c is None:
        st.warning(
            "**LLM evaluation status:** `skipped_no_api_key` — No `LLM_API_KEY` was configured when "
            "`scripts/run_evaluation.py` ran. No LLM metrics were fabricated. "
            "Configure `LLM_API_KEY` in `.env` and re-run `python scripts/run_evaluation.py` "
            "to populate actual Gemini comparison results."
        )
        st.markdown("**ML Baseline on the 60-Review Balanced Sample (measured):**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "System": "TF-IDF + Logistic Regression",
                        "Macro F1": ml_c["macro_f1"],
                        "Accuracy": ml_c["accuracy"],
                        "Macro Precision": ml_c["macro_precision"],
                        "Macro Recall": ml_c["macro_recall"],
                        "Invalid Outputs": ml_c["invalid_predictions"],
                        "Avg Latency (ms)": ml_c["avg_latency_ms"],
                        "Cost / Review (USD)": ml_c["estimated_cost_per_prediction_usd"],
                    }
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        rows = [
            {
                "System": "TF-IDF + Logistic Regression",
                "Macro F1": ml_c["macro_f1"],
                "Accuracy": ml_c["accuracy"],
                "Macro Precision": ml_c["macro_precision"],
                "Macro Recall": ml_c["macro_recall"],
                "Invalid Outputs": ml_c["invalid_predictions"],
                "Avg Latency (ms)": ml_c["avg_latency_ms"],
                "Cost / Review (USD)": ml_c["estimated_cost_per_prediction_usd"],
            },
            {
                "System": f"LLM ({llm_c['model_name']})",
                "Macro F1": llm_c["macro_f1"],
                "Accuracy": llm_c["accuracy"],
                "Macro Precision": llm_c["macro_precision"],
                "Macro Recall": llm_c["macro_recall"],
                "Invalid Outputs": llm_c["invalid_predictions"],
                "Avg Latency (ms)": llm_c["avg_latency_ms"],
                "Cost / Review (USD)": llm_c["estimated_cost_per_prediction_usd"],
            },
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        ab = comp.get("agreement_breakdown")
        if ab:
            st.write(
                f"Both correct: **{ab['both_correct']}** · Both wrong: **{ab['both_wrong']}** · "
                f"ML only correct: **{ab['ml_only_correct']}** · LLM only correct: **{ab['llm_only_correct']}**"
            )
else:
    st.info("Run `python scripts/run_evaluation.py` to generate comparison metrics.")

st.divider()
st.subheader("5. Error Analysis — Highest-Confidence ML Misclassifications")
errors = metrics.get("error_examples", [])
if errors:
    err_df = pd.DataFrame(
        [
            {
                "True": e["true_label"],
                "Predicted": e["predicted_label"],
                "Confidence": e["confidence"],
                "Review Excerpt": e["text"],
            }
            for e in errors
        ]
    )
    st.dataframe(err_df, use_container_width=True, hide_index=True)
