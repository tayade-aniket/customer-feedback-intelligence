"""CSV dataset loading, validation, and label-mapping utilities."""

from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd

from app.schemas.feedback import DatasetValidationSummary


VALID_SENTIMENTS = {"negative", "neutral", "positive"}

COMMON_TEXT_COLUMNS = [
    "Review Text",
    "review_text",
    "review",
    "text",
    "feedback",
    "comment",
    "comments",
    "body",
    "message",
]

COMMON_LABEL_COLUMNS = [
    "sentiment",
    "Sentiment",
    "label",
    "Label",
    "Rating",
    "rating",
    "stars",
    "score",
]

COMMON_DATE_COLUMNS = [
    "date",
    "Date",
    "review_date",
    "Review Date",
    "created_at",
    "timestamp",
    "time",
]


def rating_to_sentiment(rating: object) -> Optional[str]:
    """Map a numeric 1-5 star rating to negative/neutral/positive.

    Returns None when the value cannot be parsed as a valid rating in [1, 5].
    """
    try:
        value = float(rating)
    except (TypeError, ValueError):
        return None
    if pd.isna(value) or value < 1 or value > 5:
        return None
    if value <= 2:
        return "negative"
    if value == 3:
        return "neutral"
    return "positive"


def normalize_sentiment_label(value: object) -> Optional[str]:
    """Normalize a string sentiment label or 1-5 star rating.

    Returns None for missing, ambiguous, or unsupported values.
    """
    if value is None or pd.isna(value):
        return None

    # Handle numeric ratings first (e.g., 1..5).
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return rating_to_sentiment(value)

    text = str(value).strip().lower()
    if not text:
        return None

    if text in {"negative", "neg", "bad", "poor"}:
        return "negative"
    if text in {"neutral", "neu", "mixed", "average"}:
        return "neutral"
    if text in {"positive", "pos", "good", "great"}:
        return "positive"

    # Try parsing numeric string like "5" or "4.0".
    return rating_to_sentiment(text)


def load_csv_safely(source: Union[Path, str, BytesIO, bytes]) -> pd.DataFrame:
    """Read a CSV file with UTF-8/latin-1 fallback and clear error messages."""
    try:
        if isinstance(source, bytes):
            raw_bytes = source
            try:
                df = pd.read_csv(BytesIO(raw_bytes), encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(BytesIO(raw_bytes), encoding="latin-1")
        elif isinstance(source, BytesIO):
            raw_bytes = source.getvalue()
            try:
                df = pd.read_csv(BytesIO(raw_bytes), encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(BytesIO(raw_bytes), encoding="latin-1")
        else:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"CSV file not found: {path}")
            try:
                df = pd.read_csv(path, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(path, encoding="latin-1")
    except FileNotFoundError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("The CSV file contains headers but no data rows.")
    if len(df.columns) == 0:
        raise ValueError("The CSV file has no columns.")
    return df


def suggest_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    """Return the first matching column name from candidates (case-insensitive)."""
    lower_map = {col.lower(): col for col in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def validate_dataset(
    df: pd.DataFrame,
    text_column: str,
    label_column: Optional[str] = None,
    date_column: Optional[str] = None,
    filename: str = "uploaded.csv",
) -> Tuple[pd.DataFrame, DatasetValidationSummary]:
    """Validate an uploaded reviews DataFrame and return cleaned rows plus report.

    Does NOT drop duplicate texts automatically in the returned clean frame so
    downstream EDA can inspect duplicates; instead, it reports exact duplicate
    counts clearly and flags warnings.
    """
    if text_column not in df.columns:
        raise ValueError(
            f"Text column '{text_column}' was not found. Available columns: {list(df.columns)}"
        )
    if label_column and label_column not in df.columns:
        raise ValueError(
            f"Label column '{label_column}' was not found. Available columns: {list(df.columns)}"
        )
    if date_column and date_column not in df.columns:
        raise ValueError(
            f"Date column '{date_column}' was not found. Available columns: {list(df.columns)}"
        )

    warnings: List[str] = []
    total_rows = len(df)
    text_series = df[text_column]

    missing_mask = text_series.isna()
    missing_text_rows = int(missing_mask.sum())

    stripped_text = text_series.fillna("").astype(str).str.strip()
    empty_mask = (~missing_mask) & (stripped_text == "")
    empty_or_whitespace_rows = int(empty_mask.sum())

    valid_mask = ~(missing_mask | empty_mask)
    cleaned = df.loc[valid_mask].copy()
    cleaned["_review_text"] = cleaned[text_column].astype(str).str.strip()

    normalized_texts = cleaned["_review_text"].str.lower().str.replace(r"\s+", " ", regex=True)
    duplicate_exact_text_rows = int(normalized_texts.duplicated().sum())

    invalid_label_rows = 0
    label_distribution: Dict[str, int] = {}

    if label_column:
        cleaned["_sentiment"] = cleaned[label_column].apply(normalize_sentiment_label)
        invalid_label_mask = cleaned["_sentiment"].isna()
        invalid_label_rows = int(invalid_label_mask.sum())
        if invalid_label_rows > 0:
            warnings.append(
                f"{invalid_label_rows} row(s) had missing or unrecognized labels in '{label_column}'."
            )
        counts = cleaned.loc[~invalid_label_mask, "_sentiment"].value_counts().to_dict()
        label_distribution = {str(k): int(v) for k, v in counts.items()}
        if len(label_distribution) > 0:
            max_count = max(label_distribution.values())
            min_count = min(label_distribution.values())
            if min_count > 0 and max_count / min_count >= 3:
                warnings.append(
                    "Significant class imbalance detected. Macro F1-score should be prioritized over accuracy."
                )

    if date_column:
        parsed_dates = pd.to_datetime(cleaned[date_column], errors="coerce")
        invalid_dates = int(parsed_dates.isna().sum())
        cleaned["_review_date"] = parsed_dates
        if invalid_dates == len(cleaned):
            warnings.append(f"Column '{date_column}' could not be parsed as valid dates.")
        elif invalid_dates > 0:
            warnings.append(f"{invalid_dates} row(s) in '{date_column}' could not be parsed as dates.")

    if missing_text_rows > 0:
        warnings.append(f"{missing_text_rows} row(s) have missing review text and were excluded.")
    if empty_or_whitespace_rows > 0:
        warnings.append(f"{empty_or_whitespace_rows} row(s) have empty/whitespace-only review text.")
    if duplicate_exact_text_rows > 0:
        warnings.append(
            f"{duplicate_exact_text_rows} duplicate review text(s) detected. "
            "Deduplicate before splitting into train/test sets to prevent leakage."
        )

    summary = DatasetValidationSummary(
        filename=filename,
        total_rows=total_rows,
        total_columns=len(df.columns),
        columns=list(df.columns),
        text_column=text_column,
        label_column=label_column,
        date_column=date_column,
        missing_text_rows=missing_text_rows,
        empty_or_whitespace_rows=empty_or_whitespace_rows,
        duplicate_exact_text_rows=duplicate_exact_text_rows,
        invalid_label_rows=invalid_label_rows,
        valid_rows=len(cleaned),
        label_distribution=label_distribution,
        warnings=warnings,
    )
    return cleaned, summary
