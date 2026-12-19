"""Traditional ML sentiment classifier using TF-IDF + Logistic Regression.

All text vectorization is wrapped inside a Scikit-learn ``Pipeline`` so TF-IDF
statistics (vocabulary and IDF weights) are fitted strictly on training data.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from app.services.preprocessing import clean_text_batch


LABELS = ["negative", "neutral", "positive"]


@dataclass
class PredictionResult:
    """Single prediction result from the ML classifier."""

    predicted_sentiment: str
    probabilities: Dict[str, float]
    confidence: float
    latency_ms: float
    model_version: str


def _preprocess_series_no_punct(texts: List[str]) -> List[str]:
    return clean_text_batch(texts, remove_punctuation=False)


def _preprocess_series_strip_punct(texts: List[str]) -> List[str]:
    return clean_text_batch(texts, remove_punctuation=True)


def build_classifier_pipeline(
    remove_punctuation: bool = False,
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int = 25000,
    min_df: int = 2,
    c_value: float = 1.0,
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
) -> Pipeline:
    """Build a reproducible TF-IDF + Logistic Regression Pipeline.

    Note on ``stop_words=None``: We intentionally keep negation words such as
    "not", "no", and "never" so sentiment-inverting bigrams (e.g., "not good",
    "never again") are preserved.
    """
    cleaner_fn = _preprocess_series_strip_punct if remove_punctuation else _preprocess_series_no_punct
    return Pipeline(
        steps=[
            ("clean", FunctionTransformer(cleaner_fn, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    max_features=max_features,
                    min_df=min_df,
                    sublinear_tf=True,
                    stop_words=None,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    class_weight=class_weight,
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def compute_classification_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str] = LABELS,
) -> Dict[str, Any]:
    """Compute core classification metrics, matrix, and per-class report."""
    macro_precision = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    return {
        "labels": labels,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def evaluate_cv(
    pipeline: Pipeline,
    X_train: List[str],
    y_train: List[str],
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, float]:
    """Run stratified cross-validation strictly on the training set."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
    return {
        "cv_folds": n_splits,
        "cv_macro_f1_mean": round(float(scores.mean()), 4),
        "cv_macro_f1_std": round(float(scores.std()), 4),
    }


def get_top_terms_per_class(pipeline: Pipeline, top_n: int = 12) -> Dict[str, List[Tuple[str, float]]]:
    """Inspect highest-weight n-grams per sentiment class for interpretability."""
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()

    top_terms: Dict[str, List[Tuple[str, float]]] = {}
    for idx, label in enumerate(clf.classes_):
        coefs = clf.coef_[idx]
        top_indices = np.argsort(coefs)[::-1][:top_n]
        top_terms[str(label)] = [
            (str(feature_names[i]), round(float(coefs[i]), 4)) for i in top_indices
        ]
    return top_terms


class SentimentClassifierService:
    """Wrapper around a persisted TF-IDF + Logistic Regression artifact."""

    def __init__(self, artifact_path: Path) -> None:
        self.artifact_path = Path(artifact_path)
        self.pipeline: Optional[Pipeline] = None
        self.model_version: str = "unloaded"
        self.classes: List[str] = list(LABELS)
        self.metadata: Dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def load(self) -> bool:
        """Load the saved model artifact from disk if present."""
        if not self.artifact_path.exists():
            return False
        artifact = joblib.load(self.artifact_path)
        self.pipeline = artifact["pipeline"]
        self.model_version = artifact.get("model_version", "tfidf-logreg-v1")
        self.classes = [str(c) for c in self.pipeline.classes_]
        self.metadata = artifact.get("metadata", {})
        return True

    def save(self, pipeline: Pipeline, model_version: str, metadata: Dict[str, Any]) -> None:
        """Persist trained pipeline and metadata to disk."""
        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": pipeline,
                "model_version": model_version,
                "metadata": metadata,
            },
            self.artifact_path,
        )
        self.pipeline = pipeline
        self.model_version = model_version
        self.classes = [str(c) for c in pipeline.classes_]
        self.metadata = metadata

    def predict_one(self, text: str) -> PredictionResult:
        """Predict sentiment and class probabilities for one review."""
        if not self.is_loaded or self.pipeline is None:
            raise RuntimeError(
                "Sentiment classifier model is not loaded. Run scripts/train_classifier.py first."
            )
        start = time.perf_counter()
        probs = self.pipeline.predict_proba([text])[0]
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        prob_dict = {label: round(float(p), 4) for label, p in zip(self.classes, probs)}
        best_idx = int(np.argmax(probs))
        best_label = self.classes[best_idx]

        return PredictionResult(
            predicted_sentiment=best_label,
            probabilities=prob_dict,
            confidence=round(float(probs[best_idx]), 4),
            latency_ms=round(elapsed_ms, 3),
            model_version=self.model_version,
        )

    def predict_batch(self, texts: List[str]) -> Tuple[List[PredictionResult], float]:
        """Predict sentiment for a batch of reviews using vectorized inference."""
        if not self.is_loaded or self.pipeline is None:
            raise RuntimeError(
                "Sentiment classifier model is not loaded. Run scripts/train_classifier.py first."
            )
        start = time.perf_counter()
        prob_matrix = self.pipeline.predict_proba(texts)
        total_ms = (time.perf_counter() - start) * 1000.0
        per_item_ms = total_ms / max(len(texts), 1)

        results: List[PredictionResult] = []
        for probs in prob_matrix:
            prob_dict = {label: round(float(p), 4) for label, p in zip(self.classes, probs)}
            best_idx = int(np.argmax(probs))
            results.append(
                PredictionResult(
                    predicted_sentiment=self.classes[best_idx],
                    probabilities=prob_dict,
                    confidence=round(float(probs[best_idx]), 4),
                    latency_ms=round(per_item_ms, 3),
                    model_version=self.model_version,
                )
            )
        return results, round(total_ms, 3)


def collect_error_examples(
    texts: List[str],
    y_true: List[str],
    y_pred: List[str],
    prob_matrix: np.ndarray,
    classes: List[str],
    max_examples: int = 15,
) -> List[Dict[str, Any]]:
    """Collect misclassified reviews sorted by prediction confidence (hardest errors)."""
    rows: List[Dict[str, Any]] = []
    for text, true_lbl, pred_lbl, probs in zip(texts, y_true, y_pred, prob_matrix):
        if true_lbl != pred_lbl:
            best_prob = float(np.max(probs))
            rows.append(
                {
                    "text": text[:300] + ("..." if len(text) > 300 else ""),
                    "true_label": true_lbl,
                    "predicted_label": pred_lbl,
                    "confidence": round(best_prob, 4),
                    "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
                }
            )
    rows.sort(key=lambda r: r["confidence"], reverse=True)
    return rows[:max_examples]
