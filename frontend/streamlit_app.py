"""Main Streamlit entry point for Customer Feedback Intelligence."""

import streamlit as st

from ui_helpers import apply_page_style, render_badge, render_kpi_card, render_sidebar_status, load_json_report


st.set_page_config(
    page_title="Customer Feedback Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_page_style()
render_sidebar_status()

st.title("Customer Feedback Intelligence")
st.markdown(
    "Analyze customer reviews using **traditional ML sentiment classification**, "
    "**unsupervised NMF topic discovery**, and **structured LLM feedback summaries** — "
    "with explicit separation between dataset facts, ML predictions, and AI-generated interpretations."
)

metrics = load_json_report("metrics.json")
topics = load_json_report("topic_summary.json")
audit = load_json_report("leakage_audit.json")

c1, c2, c3, c4 = st.columns(4)
with c1:
    total = f"{audit['total_raw_rows']:,}" if audit else "—"
    render_kpi_card("Bundled Dataset", total, "CC0 public e-commerce reviews")
with c2:
    macro_f1 = f"{metrics['test_metrics']['macro_f1']:.3f}" if metrics else "—"
    render_kpi_card("ML Macro F1", macro_f1, "Unseen deduplicated test split")
with c3:
    n_topics = str(topics["n_topics"]) if topics else "—"
    render_kpi_card("Topics Discovered", n_topics, "TF-IDF + NMF (training set)")
with c4:
    lat = f"{metrics['performance']['avg_inference_latency_ms']:.3f} ms" if metrics else "—"
    render_kpi_card("ML Latency / Review", lat, "Local CPU inference")

st.divider()
st.subheader("Workflow Guide")

col_a, col_b = st.columns(2)
with col_a:
    render_badge("Dataset Facts & ML", "data")
    st.markdown(
        """
        - **Dashboard** — KPI overview, sentiment breakdown, trends (when dates exist), and top topics.
        - **Upload Reviews** — Upload any CSV, map text/label/date columns, and inspect validation checks.
        - **Sentiment Analysis** — Run single or batch TF-IDF + Logistic Regression predictions with probabilities.
        """
    )

with col_b:
    render_badge("Topics, LLM & Evaluation", "llm")
    st.markdown(
        """
        - **Topic Explorer** — Inspect NMF-derived topics, coherence/redundancy metrics, and representative quotes.
        - **AI Summary** — Generate Pydantic-validated positive/negative summaries via Google Gemini API.
        - **Model Evaluation** — Review cross-validation ablations, leakage audit checks, confusion matrix, and ML vs LLM comparison.
        """
    )

st.info(
    "**Transparency note:** This app never presents LLM-generated interpretations as verified "
    "facts. Every section labels whether information comes directly from the dataset, "
    "the Logistic Regression classifier, the NMF topic model, or the LLM API."
)
