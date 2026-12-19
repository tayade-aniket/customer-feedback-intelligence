"""Page 3: Single & Batch Sentiment Analysis (ML Model)."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui_helpers import (
    SENTIMENT_COLORS,
    api_post,
    apply_page_style,
    get_active_dataframe,
    render_badge,
    render_sidebar_status,
)


st.set_page_config(page_title="Sentiment Analysis | Customer Feedback Intelligence", page_icon="🎯", layout="wide")
apply_page_style()
render_sidebar_status()

st.title("Sentiment Analysis")
render_badge("ML Model Prediction (TF-IDF + Logistic Regression)", "ml")
st.markdown(
    "Predictions below are produced by the trained **TF-IDF + Logistic Regression** classifier "
    "served by FastAPI. These are statistical model predictions, not guaranteed ground truth."
)

tab_single, tab_batch = st.tabs(["Single Review", "Batch Analysis"])

with tab_single:
    default_example = (
        "The fabric feels really soft and fits well around the shoulders, "
        "though the zipper is a little stiff."
    )
    review_text = st.text_area("Enter a customer review", value=default_example, height=130)

    if st.button("Predict Sentiment", type="primary"):
        if not review_text.strip():
            st.warning("Please enter some review text before predicting.")
        else:
            with st.spinner("Calling FastAPI ML endpoint..."):
                data, err = api_post("/api/predict", {"text": review_text})
            if err:
                st.error(err)
            else:
                pred = data["predicted_sentiment"]
                conf = data["confidence"]
                c1, c2 = st.columns([1, 1.3])
                with c1:
                    color = SENTIMENT_COLORS.get(pred, "#475569")
                    st.markdown(
                        f"""
                        <div class="kpi-card">
                            <div class="kpi-label">Predicted Sentiment (ML)</div>
                            <div class="kpi-value" style="color: {color}; text-transform: capitalize;">{pred}</div>
                            <div class="kpi-sub">Confidence: {conf * 100:.1f}% · Latency: {data['latency_ms']:.2f} ms</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Model version: `{data['model_version']}`")
                with c2:
                    prob_df = pd.DataFrame(
                        [
                            {"Sentiment": k, "Probability": v}
                            for k, v in data["probabilities"].items()
                        ]
                    )
                    fig = px.bar(
                        prob_df,
                        x="Sentiment",
                        y="Probability",
                        color="Sentiment",
                        color_discrete_map=SENTIMENT_COLORS,
                        range_y=[0, 1],
                        text="Probability",
                    )
                    fig.update_traces(texttemplate="%{text:.2%}", textposition="outside")
                    fig.update_layout(height=250, showlegend=False, margin=dict(t=20, b=10, l=10, r=10))
                    st.plotly_chart(fig, use_container_width=True)

with tab_batch:
    df, dataset_name, _ = get_active_dataframe()
    if df is None or df.empty:
        st.info("Upload a dataset on **Upload Reviews** to run batch sentiment scoring.")
    else:
        st.write(f"Active dataset: **{dataset_name}** ({len(df):,} reviews)")
        max_rows = min(200, len(df))
        n_rows = st.slider("Number of reviews to score via FastAPI", min_value=10, max_value=max_rows, value=min(50, max_rows))
        if st.button("Run Batch Prediction"):
            sample_texts = df["_review_text"].head(n_rows).tolist()
            with st.spinner(f"Scoring {n_rows} reviews..."):
                data, err = api_post("/api/predict-batch", {"texts": sample_texts}, timeout=60)
            if err:
                st.error(err)
            else:
                rows = []
                for txt, p in zip(sample_texts, data["predictions"]):
                    rows.append(
                        {
                            "Review": txt[:140] + ("..." if len(txt) > 140 else ""),
                            "Predicted Sentiment": p["predicted_sentiment"],
                            "Confidence": round(p["confidence"], 3),
                            "Prob Negative": p["probabilities"].get("negative", 0.0),
                            "Prob Neutral": p["probabilities"].get("neutral", 0.0),
                            "Prob Positive": p["probabilities"].get("positive", 0.0),
                        }
                    )
                res_df = pd.DataFrame(rows)
                st.success(
                    f"Scored {data['count']} reviews in {data['total_latency_ms']:.1f} ms "
                    f"(avg {data['total_latency_ms'] / max(data['count'], 1):.2f} ms/review)."
                )
                st.dataframe(res_df, use_container_width=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="ml_sentiment_predictions.csv",
                    mime="text/csv",
                )
