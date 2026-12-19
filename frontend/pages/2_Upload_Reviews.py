"""Page 2: CSV Dataset Upload and Validation."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.utils.validation import (
    COMMON_DATE_COLUMNS,
    COMMON_LABEL_COLUMNS,
    COMMON_TEXT_COLUMNS,
    load_csv_safely,
    suggest_column,
    validate_dataset,
)
from ui_helpers import apply_page_style, render_badge, render_kpi_card, render_sidebar_status


st.set_page_config(page_title="Upload Reviews | Customer Feedback Intelligence", page_icon="📤", layout="wide")
apply_page_style()
render_sidebar_status()

st.title("Upload & Validate Customer Reviews")
render_badge("Dataset Validation", "data")
st.markdown(
    "Upload any CSV containing customer feedback. You can map whichever column holds the "
    "review text, an optional rating/sentiment column, and an optional date column."
)

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        raw_df = load_csv_safely(uploaded_file.getvalue())
    except ValueError as exc:
        st.error(f"Invalid CSV file: {exc}")
        st.stop()

    cols = list(raw_df.columns)
    default_text = suggest_column(cols, COMMON_TEXT_COLUMNS) or cols[0]
    default_label = suggest_column(cols, COMMON_LABEL_COLUMNS)
    default_date = suggest_column(cols, COMMON_DATE_COLUMNS)

    st.subheader("1. Map Dataset Columns")
    c1, c2, c3 = st.columns(3)
    with c1:
        text_col = st.selectbox("Review text column (required)", cols, index=cols.index(default_text))
    with c2:
        label_options = ["(None)"] + cols
        label_idx = label_options.index(default_label) if default_label else 0
        label_choice = st.selectbox("Sentiment or 1–5 rating column (optional)", label_options, index=label_idx)
        label_col = None if label_choice == "(None)" else label_choice
    with c3:
        date_options = ["(None)"] + cols
        date_idx = date_options.index(default_date) if default_date else 0
        date_choice = st.selectbox("Date/timestamp column (optional)", date_options, index=date_idx)
        date_col = None if date_choice == "(None)" else date_choice

    if st.button("Validate & Use Dataset", type="primary"):
        try:
            cleaned_df, summary = validate_dataset(
                raw_df,
                text_column=text_col,
                label_column=label_col,
                date_column=date_col,
                filename=uploaded_file.name,
            )
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        st.session_state["active_df"] = cleaned_df
        st.session_state["active_dataset_name"] = uploaded_file.name
        st.session_state["last_validation_summary"] = summary.model_dump()
        st.success(
            f"Validated **{uploaded_file.name}**: {summary.valid_rows:,} valid review(s) ready "
            "across Dashboard, Sentiment Analysis, and AI Summary."
        )

    summary_dict = st.session_state.get("last_validation_summary")
    if summary_dict and summary_dict.get("filename") == uploaded_file.name:
        st.subheader("2. Validation Report")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Total Rows", f"{summary_dict['total_rows']:,}")
        with m2:
            render_kpi_card("Valid Rows", f"{summary_dict['valid_rows']:,}")
        with m3:
            missing_total = summary_dict["missing_text_rows"] + summary_dict["empty_or_whitespace_rows"]
            render_kpi_card("Missing / Empty", f"{missing_total:,}")
        with m4:
            render_kpi_card("Exact Duplicates", f"{summary_dict['duplicate_exact_text_rows']:,}")

        if summary_dict.get("label_distribution"):
            st.markdown("**Normalized Label Distribution:**")
            st.bar_chart(pd.Series(summary_dict["label_distribution"]))

        for warn in summary_dict.get("warnings", []):
            st.warning(warn)

    st.subheader("3. Data Preview (First 10 Rows)")
    st.dataframe(raw_df.head(10), use_container_width=True)
else:
    if "active_df" in st.session_state:
        st.info(f"Currently using uploaded dataset: **{st.session_state.get('active_dataset_name')}**")
        if st.button("Reset to Bundled Public Dataset"):
            for key in ["active_df", "active_dataset_name", "last_validation_summary"]:
                st.session_state.pop(key, None)
            st.rerun()
    else:
        st.info(
            "No custom CSV uploaded yet. The dashboard currently uses the bundled "
            "**Women's Clothing E-Commerce Reviews** dataset (CC0 Public Domain)."
        )
