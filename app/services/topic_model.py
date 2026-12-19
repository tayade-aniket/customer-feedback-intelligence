"""Topic discovery using TF-IDF + Non-negative Matrix Factorization (NMF).

Important limitations documented clearly:
- Topics are discovered directly from the supplied text corpus; no topics are
  hardcoded as ground truth.
- NMF assigns soft weights over latent themes, so a single review may mention
  multiple themes (e.g., sizing AND fabric quality).
- Topic modeling is exploratory and does not automatically produce objectively
  correct business categories. Human inspection of representative documents is
  always required.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from app.services.preprocessing import clean_text_batch


# Extra domain stopwords removed ONLY for topic modeling (not sentiment) so
# generic filler words don't dominate topic term lists.
TOPIC_STOPWORDS = [
    "the", "and", "to", "a", "i", "is", "it", "of", "in", "this", "for", "that",
    "on", "was", "with", "my", "but", "not", "so", "be", "have", "as", "are",
    "very", "just", "me", "at", "all", "if", "had", "would", "or", "they", "am",
    "im", "one", "out", "up", "when", "can", "from", "there", "will", "really",
    "too", "more", "than", "get", "got", "also", "been", "because", "about",
    "what", "which", "were", "has", "do", "did", "don", "t", "s", "m", "ve", "ll", "re",
    "didn", "isn", "wasn", "wouldn", "couldn", "shouldn", "doesn", "haven",
    "you", "your", "these", "them", "those", "their", "its", "this", "that",
    "retailer", "ordered", "bought", "purchased", "tried", "usually", "normally",
    "wear", "wearing", "wore", "like", "love", "loved", "great", "good", "nice",
]


def _compute_umass_coherence(
    doc_term_binary: np.ndarray,
    vocab_index: Dict[str, int],
    topic_terms_list: List[List[str]],
    top_k: int = 8,
    eps: float = 1.0,
) -> List[float]:
    """Compute UMass-style intrinsic topic coherence from document co-occurrence.

    Formula for a topic with top words (w_1, ..., w_k):
        mean_{i > j} log( (D(w_i, w_j) + eps) / (D(w_j) + eps) )

    Values closer to 0 indicate higher co-occurrence coherence; strongly
    negative values indicate words that rarely appear in the same reviews.
    Note: UMass coherence is a rough proxy and does not replace human review.
    """
    scores: List[float] = []
    # Precompute document frequencies.
    doc_freq = np.asarray(doc_term_binary.sum(axis=0)).ravel()

    for terms in topic_terms_list:
        indices = [vocab_index[t] for t in terms[:top_k] if t in vocab_index]
        if len(indices) < 2:
            scores.append(0.0)
            continue
        pair_scores: List[float] = []
        for i in range(1, len(indices)):
            wi = indices[i]
            col_i = doc_term_binary[:, wi]
            for j in range(i):
                wj = indices[j]
                col_j = doc_term_binary[:, wj]
                co_doc = float(col_i.multiply(col_j).sum())
                denom = float(doc_freq[wj])
                pair_scores.append(float(np.log((co_doc + eps) / (denom + eps))))
        scores.append(round(float(np.mean(pair_scores)), 4))
    return scores


def _compute_term_redundancy(topic_terms_list: List[List[str]], top_k: int = 10) -> Dict[str, Any]:
    """Measure pairwise Jaccard overlap between topics' top terms."""
    sets = [set(terms[:top_k]) for terms in topic_terms_list]
    n = len(sets)
    if n < 2:
        return {"mean_pairwise_jaccard": 0.0, "max_pairwise_jaccard": 0.0, "most_similar_pair": None}

    overlaps: List[float] = []
    best_pair = (0, 1, 0.0)
    for i in range(n):
        for j in range(i + 1, n):
            union_size = len(sets[i] | sets[j])
            jaccard = len(sets[i] & sets[j]) / union_size if union_size > 0 else 0.0
            overlaps.append(jaccard)
            if jaccard > best_pair[2]:
                best_pair = (i, j, jaccard)

    return {
        "mean_pairwise_jaccard": round(float(np.mean(overlaps)), 4),
        "max_pairwise_jaccard": round(float(best_pair[2]), 4),
        "most_similar_pair": {
            "topic_a": best_pair[0],
            "topic_b": best_pair[1],
            "jaccard_overlap": round(float(best_pair[2]), 4),
        },
    }


def _auto_label_from_terms(terms: List[str]) -> str:
    """Create a short human-readable label directly from top discovered terms."""
    return " / ".join(terms[:3]).title() if terms else "Unlabeled Topic"


def fit_nmf_topics(
    texts: List[str],
    n_topics: int = 8,
    max_features: int = 5000,
    min_df: int = 5,
    max_df: float = 0.85,
    top_n_terms: int = 10,
    n_representative_docs: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit a TF-IDF + NMF topic model strictly on the supplied texts.

    Returns both the fitted objects (for persistence) and a JSON-serializable
    inspection summary including coherence, redundancy, and representative reviews.
    """
    cleaned = clean_text_batch(texts, remove_punctuation=True)
    # Filter empty cleaned texts while keeping original text aligned.
    pairs = [(raw, cln) for raw, cln in zip(texts, cleaned) if cln.strip()]
    if len(pairs) < max(n_topics, 10):
        raise ValueError(
            f"Need at least {max(n_topics, 10)} non-empty reviews for {n_topics} topics."
        )

    raw_kept = [p[0] for p in pairs]
    cleaned_kept = [p[1] for p in pairs]

    effective_min_df = min(min_df, max(1, len(cleaned_kept) // 20))
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=effective_min_df,
        max_df=max_df,
        stop_words=TOPIC_STOPWORDS,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(cleaned_kept)

    nmf = NMF(
        n_components=n_topics,
        init="nndsvda",
        max_iter=400,
        random_state=random_state,
    )
    doc_topic_matrix = nmf.fit_transform(tfidf_matrix)
    feature_names = vectorizer.get_feature_names_out()

    # Build binary document-term matrix for UMass coherence on unigrams/bigrams.
    count_vec = CountVectorizer(
        vocabulary=vectorizer.vocabulary_,
        binary=True,
        ngram_range=(1, 2),
    )
    doc_term_binary = count_vec.transform(cleaned_kept)

    dominant_topic = np.argmax(doc_topic_matrix, axis=1)
    total_docs = len(raw_kept)

    topic_terms_list: List[List[str]] = []
    for topic_idx in range(n_topics):
        top_indices = np.argsort(nmf.components_[topic_idx])[::-1][:top_n_terms]
        topic_terms_list.append([str(feature_names[i]) for i in top_indices])

    coherence_scores = _compute_umass_coherence(
        doc_term_binary=doc_term_binary,
        vocab_index=vectorizer.vocabulary_,
        topic_terms_list=topic_terms_list,
    )
    redundancy = _compute_term_redundancy(topic_terms_list)

    topics: List[Dict[str, Any]] = []
    for topic_idx in range(n_topics):
        weights = doc_topic_matrix[:, topic_idx]
        doc_indices = np.where(dominant_topic == topic_idx)[0]
        doc_count = int(len(doc_indices))

        # Rank documents assigned to this topic by strength; fall back globally if empty.
        if len(doc_indices) > 0:
            ranked = doc_indices[np.argsort(weights[doc_indices])[::-1]]
        else:
            ranked = np.argsort(weights)[::-1]

        rep_reviews: List[str] = []
        seen = set()
        for idx in ranked:
            snippet = str(raw_kept[idx]).strip()
            short_key = snippet.lower()[:120]
            if short_key not in seen:
                seen.add(short_key)
                rep_reviews.append(snippet[:320] + ("..." if len(snippet) > 320 else ""))
            if len(rep_reviews) >= n_representative_docs:
                break

        terms = topic_terms_list[topic_idx]
        topics.append(
            {
                "topic_id": topic_idx,
                "auto_label": _auto_label_from_terms(terms),
                "top_terms": terms,
                "document_count": doc_count,
                "share_pct": round((doc_count / total_docs) * 100.0, 2),
                "umass_coherence": coherence_scores[topic_idx],
                "representative_reviews": rep_reviews,
            }
        )

    summary = {
        "method": "TF-IDF + NMF",
        "n_topics": n_topics,
        "documents_fitted": total_docs,
        "mean_umass_coherence": round(float(np.mean(coherence_scores)), 4),
        "redundancy": redundancy,
        "reconstruction_error": round(float(nmf.reconstruction_err_), 4),
        "topics": topics,
    }

    return {
        "vectorizer": vectorizer,
        "nmf": nmf,
        "summary": summary,
    }


class TopicModelService:
    """Wrapper around a persisted TF-IDF + NMF topic model artifact."""

    def __init__(self, artifact_path: Path) -> None:
        self.artifact_path = Path(artifact_path)
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.nmf: Optional[NMF] = None
        self.summary: Dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self.vectorizer is not None and self.nmf is not None

    def load(self) -> bool:
        """Load saved topic model artifact if it exists."""
        if not self.artifact_path.exists():
            return False
        artifact = joblib.load(self.artifact_path)
        self.vectorizer = artifact["vectorizer"]
        self.nmf = artifact["nmf"]
        self.summary = artifact.get("summary", {})
        return True

    def save(self, fitted: Dict[str, Any]) -> None:
        """Save fitted vectorizer, NMF model, and summary report to disk."""
        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted, self.artifact_path)
        self.vectorizer = fitted["vectorizer"]
        self.nmf = fitted["nmf"]
        self.summary = fitted["summary"]

    def assign_topics(self, texts: List[str]) -> List[int]:
        """Assign dominant topic IDs to new reviews using the fitted NMF model."""
        if not self.is_loaded or self.vectorizer is None or self.nmf is None:
            raise RuntimeError(
                "Topic model is not loaded. Run scripts/run_topic_analysis.py first."
            )
        cleaned = clean_text_batch(texts, remove_punctuation=True)
        tfidf = self.vectorizer.transform(cleaned)
        doc_topic = self.nmf.transform(tfidf)
        return [int(i) for i in np.argmax(doc_topic, axis=1)]
