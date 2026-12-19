"""Page 1: Executive Dashboard Overview."""

import plotly.express as px
import pandas as pd
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui_helpers import (
    SENTIMENT_COLORS,
    apply_page_style,
    get_active_dataframe,
    load_json_report,
    render_badge,
    render_kpi_card,
    render_sidebar_status,
)


st.set_page_config(page_title="Dashboard | Customer Feedback Intelligence", page_icon="📊", layout="wide")
apply_page_style()
render_sidebar_status()

st.title("Feedback Overview Dashboard")
df, dataset_name, is_uploaded = get_active_dataframe()
metrics = load_json_report("metrics.json")
topic_report = load_json_report("topic_summary.json")

render_badge(f"Source: {dataset_name}", "data")

if df is None or df.empty:
    st.warning("No dataset found. Upload a CSV on the **Upload Reviews** page.")
    st.stop()

total_reviews = len(df)
has_sentiment = "_sentiment" in df.columns and df["_sentiment"].notna().any()
has_dates = "_review_date" in df.columns and df["_review_date"].notna().any()

counts = df["_sentiment"].value_counts().to_dict() if has_sentiment else {}
pos_count = int(counts.get("positive", 0))
neu_count = int(counts.get("neutral", 0))
neg_count = int(counts.get("negative", 0))

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Total Valid Reviews", f"{total_reviews:,}", "Non-empty review records")
with c2:
    pct = f"{pos_count / total_reviews * 100:.1f}%" if has_sentiment else "N/A"
    render_kpi_card("Positive", f"{pos_count:,}" if has_sentiment else "—", pct if has_sentiment else "No label column")
with c3:
    pct = f"{neg_count / total_reviews * 100:.1f}%" if has_sentiment else "N/A"
    render_kpi_card("Negative", f"{neg_count:,}" if has_sentiment else "—", pct if has_sentiment else "No label column")
with c4:
    if metrics:
        render_kpi_card(
            "Baseline Macro F1",
            f"{metrics['test_metrics']['macro_f1']:.3f}",
            f"Accuracy: {metrics['test_metrics']['accuracy']:.3f}",
        )
    else:
        render_kpi_card("Baseline Macro F1", "—", "Train classifier first")

st.divider()

left, right = st.columns(2)
with left:
    st.subheader("Sentiment Distribution")
    if has_sentiment:
        sent_df = (
            df["_sentiment"]
            .dropna()
            .value_counts()
            .reindex(["positive", "neutral", "negative"], fill_value=0)
            .reset_index()
        )
        sent_df.columns = ["Sentiment", "Count"]
        fig = px.pie(
            sent_df,
            names="Sentiment",
            values="Count",
            hole=0.5,
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
        )
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "No sentiment/rating column is selected for this dataset. "
            "Run batch predictions on the **Sentiment Analysis** page or select a label column on **Upload Reviews**."
        )

with right:
    st.subheader("Review Length Distribution (Words)")
    word_counts = df["_review_text"].astype(str).str.split().str.len()
    clipped = word_counts.clip(upper=word_counts.quantile(0.99) if len(word_counts) > 10 else 200)
    fig_len = px.histogram(
        clipped,
        nbins=30,
        labels={"value": "Words per Review", "count": "Reviews"},
        color_discrete_sequence=["#2563eb"],
    )
    fig_len.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=320)
    st.plotly_chart(fig_len, use_container_width=True)

st.divider()
st.subheader("Sentiment Trend Over Time")
if has_dates and has_sentiment:
    trend_df = df.dropna(subset=["_review_date", "_sentiment"]).copy()
    trend_df["Month"] = trend_df["_review_date"].dt.to_period("M").astype(str)
    grouped = trend_df.groupby(["Month", "_sentiment"]).size().reset_index(name="Count")
    fig_trend = px.line(
        grouped,
        x="Month",
        y="Count",
        color="_sentiment",
        markers=True,
        color_discrete_map=SENTIMENT_COLORS,
    )
    fig_trend.update_layout(height=320, margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fig_trend, use_container_width=True)
else:
    st.info(
        "No date/timestamp column is present in the active dataset. "
        "Upload a CSV with a date column on **Upload Reviews** to enable monthly sentiment trend charts."
    )

st.divider()
col_topics, col_model = st.columns([1.3, 1])

with col_topics:
    render_badge("Derived via TF-IDF + NMF (Training Set)", "topic")
    st.subheader("Most Common Discovered Topics")
    if topic_report and topic_report.get("topics"):
        t_df = pd.DataFrame(topic_report["topics"]).sort_values("share_pct", ascending=True)
        fig_topic = px.bar(
            t_df,
            x="share_pct",
            y="auto_label",
            orientation="h",
            labels={"share_pct": "Share of Training Reviews (%)", "auto_label": "Discovered Topic"},
            color_discrete_sequence=["#0f766e"],
            text="share_pct",
        )
        fig_topic.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_topic.update_layout(
            height=340,
            margin=dict(t=10, b=10, l=10, r=45),
            xaxis=dict(range=[0, float(t_df["share_pct"].max()) * 1.25]),
        )
        st.plotly_chart(fig_topic, use_container_width=True)
    else:
        st.info("Topic analysis report not found. Run `python scripts/run_topic_analysis.py`.")

with col_model:
    render_badge("Saved Evaluation Metrics", "ml")
    st.subheader("Top Model Indicators")
    if metrics and metrics.get("top_terms_per_class"):
        terms = metrics["top_terms_per_class"]
        for label in ["negative", "positive"]:
            st.markdown(f"**Strongest `{label}` n-grams (Logistic Regression):**")
            items = [f"`{w}`" for w, _ in terms.get(label, [])[:8]]
            st.write(", ".join(items))
        st.divider()
        st.markdown("**Model snapshot**")
        tm = metrics["test_metrics"]
        st.write(
            f"- Accuracy: **{tm['accuracy']:.3f}**  \n"
            f"- Macro Precision: **{tm['macro_precision']:.3f}**  \n"
            f"- Macro Recall: **{tm['macro_recall']:.3f}**  \n"
            f"- Macro F1: **{tm['macro_f1']:.3f}**  \n"
            f"- Weighted F1: **{tm['weighted_f1']:.3f}**"
        )
    else:
        st.info("Run `python scripts/train_classifier.py` to generate model metrics.")
