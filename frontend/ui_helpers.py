"""Shared UI styling, API helpers, and dataset state utilities for Streamlit."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "womens_clothing_reviews.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

SENTIMENT_COLORS = {
    "positive": "#16a34a",
    "neutral": "#d97706",
    "negative": "#dc2626",
    "invalid": "#64748b",
}


def apply_page_style() -> None:
    """Apply clean, restrained product-analytics CSS across all pages."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1200px;
            }
            .kpi-card {
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 1rem 1.15rem;
                margin-bottom: 0.5rem;
                min-height: 132px;
                display: flex;
                flex-direction: column;
                justify-content: center;
            }
            .kpi-label {
                color: #475569;
                font-size: 0.80rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.25rem;
            }
            .kpi-value {
                color: #0f172a;
                font-size: 1.65rem;
                font-weight: 700;
                line-height: 1.2;
            }
            .kpi-sub {
                color: #64748b;
                font-size: 0.80rem;
                margin-top: 0.2rem;
            }
            .provenance-badge {
                display: inline-block;
                padding: 0.2rem 0.6rem;
                border-radius: 999px;
                font-size: 0.74rem;
                font-weight: 600;
                letter-spacing: 0.02em;
                margin-bottom: 0.4rem;
            }
            .badge-ml {
                background: #dbeafe;
                color: #1e40af;
            }
            .badge-llm {
                background: #f3e8ff;
                color: #6b21a8;
            }
            .badge-data {
                background: #dcfce7;
                color: #166534;
            }
            .badge-topic {
                background: #fef3c7;
                color: #92400e;
            }
            .review-quote {
                background: #f8fafc;
                border-left: 3px solid #94a3b8;
                padding: 0.65rem 0.9rem;
                border-radius: 0 6px 6px 0;
                margin-bottom: 0.55rem;
                color: #1e293b;
                font-size: 0.92rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a compact KPI metric card."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge(label: str, kind: str = "data") -> None:
    """Render a provenance badge clearly separating data, ML, topics, and LLM."""
    st.markdown(
        f'<span class="provenance-badge badge-{kind}">{label}</span>',
        unsafe_allow_html=True,
    )


def check_api_health() -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Ping the FastAPI backend health endpoint."""
    try:
        resp = requests.get(f"{API_BASE_URL}/api/health", timeout=2.5)
        if resp.status_code == 200:
            return True, resp.json()
        return False, None
    except requests.RequestException:
        return False, None


def render_sidebar_status() -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Show backend status and active dataset name in the sidebar."""
    ok, info = check_api_health()
    with st.sidebar:
        st.markdown("### System Status")
        if ok and info:
            st.success("FastAPI Backend: Connected")
            st.caption(
                f"ML Model: {'Loaded' if info.get('classifier_loaded') else 'Not loaded'}  \n"
                f"Topic Model: {'Loaded' if info.get('topic_model_loaded') else 'Not loaded'}  \n"
                f"LLM API: {'Configured' if info.get('llm_configured') else 'Not configured'}"
            )
        else:
            st.warning("FastAPI Backend: Offline")
            st.caption(
                "Start backend with:  \n`uvicorn app.main:app --reload`  \n"
                "Saved reports still display in read-only mode."
            )

        dataset_name = st.session_state.get("active_dataset_name", "Women's Clothing Reviews (bundled)")
        st.divider()
        st.caption(f"**Active Dataset:**  \n{dataset_name}")
    return ok, info


def load_json_report(filename: str) -> Optional[Dict[str, Any]]:
    """Load a JSON report from reports/ if present."""
    path = REPORTS_DIR / filename
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_default_dataset() -> Optional[pd.DataFrame]:
    """Load the bundled public reviews dataset if available locally."""
    if not DEFAULT_DATASET_PATH.exists():
        return None
    df = pd.read_csv(DEFAULT_DATASET_PATH)
    df = df.dropna(subset=["Review Text"]).copy()
    df["_review_text"] = df["Review Text"].astype(str).str.strip()
    df = df[df["_review_text"] != ""].copy()

    def _map_rating(val: Any) -> Optional[str]:
        try:
            r = float(val)
        except (TypeError, ValueError):
            return None
        if r <= 2:
            return "negative"
        if r == 3:
            return "neutral"
        if r >= 4:
            return "positive"
        return None

    if "Rating" in df.columns:
        df["_sentiment"] = df["Rating"].apply(_map_rating)
    return df


def get_active_dataframe() -> Tuple[Optional[pd.DataFrame], str, bool]:
    """Return (dataframe, dataset_name, is_uploaded)."""
    uploaded = st.session_state.get("active_df")
    if uploaded is not None:
        return uploaded, st.session_state.get("active_dataset_name", "Uploaded CSV"), True
    default_df = load_default_dataset()
    return default_df, "Women's Clothing Reviews (bundled CC0 dataset)", False


def api_post(endpoint: str, payload: Dict[str, Any], timeout: int = 30) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Send a POST request to FastAPI and return (json_data, error_message)."""
    try:
        resp = requests.post(f"{API_BASE_URL}{endpoint}", json=payload, timeout=timeout)
    except requests.ConnectionError:
        return None, (
            f"Cannot connect to FastAPI backend at {API_BASE_URL}. "
            "Start it with `uvicorn app.main:app --reload`."
        )
    except requests.Timeout:
        return None, "Request timed out while waiting for the backend."
    except requests.RequestException as exc:
        return None, f"Request failed: {exc}"

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        return None, f"API error ({resp.status_code}): {detail}"

    return resp.json(), None
