"""Unit tests for TF-IDF + NMF topic discovery."""

from pathlib import Path

import pytest

from app.services.topic_model import TopicModelService, fit_nmf_topics


def test_fit_nmf_topics_structure_and_assignment(tmp_path: Path):
    corpus = (
        ["shipping delivery package arrived late damaged box"] * 8
        + ["soft cotton fabric quality stitching zipper material"] * 8
        + ["size chart small tight sleeves length waist fit"] * 8
        + ["customer service refund return email support helpful"] * 8
    )

    fitted = fit_nmf_topics(corpus, n_topics=4, min_df=2, top_n_terms=6, random_state=42)
    summary = fitted["summary"]
    assert summary["n_topics"] == 4
    assert len(summary["topics"]) == 4
    assert "mean_umass_coherence" in summary
    assert "redundancy" in summary

    for topic in summary["topics"]:
        assert len(topic["top_terms"]) == 6
        assert len(topic["representative_reviews"]) >= 1

    artifact_path = tmp_path / "topic_model.joblib"
    service = TopicModelService(artifact_path)
    service.save(fitted)

    reloaded = TopicModelService(artifact_path)
    assert reloaded.load() is True
    assigned = reloaded.assign_topics(["package arrived late", "soft cotton fabric"])
    assert len(assigned) == 2
    assert all(0 <= idx < 4 for idx in assigned)


def test_fit_nmf_topics_too_few_docs_raises():
    with pytest.raises(ValueError, match="Need at least"):
        fit_nmf_topics(["short review"], n_topics=5)
