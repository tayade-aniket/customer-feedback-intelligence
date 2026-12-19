"""Page 4: NMF Topic Explorer."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui_helpers import (
    API_BASE_URL,
    apply_page_style,
    load_json_report,
    render_badge,
    render_kpi_card,
    render_sidebar_status,
)


st.set_page_config(page_title="Topic Explorer | Customer Feedback Intelligence", page_icon="🧭", layout="wide")
apply_page_style()
render_sidebar_status()

st.title("Topic Explorer")
render_badge("Derived via TF-IDF + NMF (Unsupervised)", "topic")
st.warning(
    "**Important limitation:** Topic modeling discovers latent word co-occurrence patterns from the "
    "training reviews. It does **not** automatically produce objectively correct business categories — "
    "always inspect the representative reviews below to judge whether a topic is meaningful."
)

report = load_json_report("topic_summary.json")
if not report:
    # Fall back to API endpoint if local report is missing.
    try:
        resp = requests.get(f"{API_BASE_URL}/api/topics", timeout=5)
        if resp.status_code == 200:
            report = resp.json()
    except requests.RequestException:
        report = None

if not report or not report.get("topics"):
    st.info("No topic model report found yet. Run `python scripts/run_topic_analysis.py`.")
    st.stop()

topics = report["topics"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Topics", str(report.get("n_topics", len(topics))), "Selected from k ∈ {6, 8, 10}")
with c2:
    coh = report.get("mean_umass_coherence")
    render_kpi_card("Mean UMass Coherence", f"{coh:.3f}" if coh is not None else "—", "Closer to 0 is better")
with c3:
    red = report.get("redundancy", {}).get("mean_pairwise_jaccard")
    render_kpi_card("Mean Term Overlap", f"{red:.3f}" if red is not None else "—", "Pairwise Jaccard (lower = distinct)")
with c4:
    docs = report.get("documents_fitted")
    render_kpi_card("Training Reviews", f"{docs:,}" if docs else "—", "Test set kept unseen")

st.divider()

t_df = pd.DataFrame(topics).sort_values("share_pct", ascending=True)
fig = px.bar(
    t_df,
    x="share_pct",
    y="auto_label",
    orientation="h",
    text="share_pct",
    labels={"share_pct": "Share of Reviews (%)", "auto_label": "Auto-label (Top 3 Terms)"},
    color_discrete_sequence=["#0f766e"],
)
fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
fig.update_layout(
    height=340,
    margin=dict(t=10, b=10, l=10, r=45),
    xaxis=dict(range=[0, float(t_df["share_pct"].max()) * 1.25]),
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Inspect a Discovered Topic")
options = {f"Topic {t['topic_id']}: {t['auto_label']} ({t['share_pct']}%)": t for t in topics}
selected_key = st.selectbox("Select topic", list(options.keys()))
selected = options[selected_key]

col_l, col_r = st.columns([1, 2])
with col_l:
    st.markdown(f"**Documents assigned:** {selected['document_count']:,} ({selected['share_pct']}%)")
    if "umass_coherence" in selected:
        st.markdown(f"**UMass coherence:** `{selected['umass_coherence']:.4f}`")
    st.markdown("**Top weighted terms:**")
    st.write(", ".join([f"`{term}`" for term in selected["top_terms"]]))

with col_r:
    st.markdown("**Representative Customer Reviews (actual dataset quotes):**")
    for idx, rev in enumerate(selected.get("representative_reviews", []), start=1):
        st.markdown(
            f'<div class="review-quote"><strong>Example {idx}:</strong> "{rev}"</div>',
            unsafe_allow_html=True,
        )

if report.get("topic_count_comparison"):
    with st.expander("Topic Count Selection Comparison (k = 6, 8, 10)"):
        comp_df = pd.DataFrame(report["topic_count_comparison"])
        st.dataframe(comp_df, use_container_width=True)
        st.caption(report.get("selection_note", ""))
