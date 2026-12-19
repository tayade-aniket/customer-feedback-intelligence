"""API endpoint tests using FastAPI TestClient with mocked LLM analyzer."""

from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas.feedback import LLMFeedbackSummary
from app.services.classifier import SentimentClassifierService, build_classifier_pipeline
from app.services.llm_analyzer import LLMNotConfiguredError
from app.services.topic_model import TopicModelService, fit_nmf_topics


class _MockLLMAnalyzer:
    def __init__(self, configured: bool = True):
        self.configured = configured
        self.settings = Settings(LLM_API_KEY="mock-key" if configured else None)

    def summarize_reviews(self, reviews, review_ids=None, max_reviews=40):
        if not self.configured:
            raise LLMNotConfiguredError("LLM_API_KEY is not configured.")
        return {
            "model_used": "gemini-3.5-flash-lite",
            "reviews_analyzed": len(reviews),
            "total_reviews_submitted": len(reviews),
            "latency_ms": 120.5,
            "estimated_cost_usd": 0.00004,
            "summary": LLMFeedbackSummary(
                overall_summary="Mock summary grounded in sample reviews.",
                positive_themes=["Comfort"],
                negative_themes=["Sizing"],
                suggested_actions=["Consider adding fit guidance."],
                supporting_examples=[
                    {"review_id": "R1", "sentiment": "positive", "excerpt": reviews[0][:30]}
                ],
            ),
        }


@pytest.fixture()
def client():
    app = create_app()
    texts = [
        "terrible fit hated it",
        "awful cheap fabric broke",
        "okay nothing special",
        "decent average item",
        "love this comfortable dress",
        "amazing quality soft fabric",
    ] * 4
    labels = ["negative", "negative", "neutral", "neutral", "positive", "positive"] * 4

    pipe = build_classifier_pipeline(min_df=1, random_state=42)
    pipe.fit(texts, labels)

    classifier = SentimentClassifierService(Settings().classifier_artifact_path)
    classifier.pipeline = pipe
    classifier.model_version = "test-v1"
    classifier.classes = [str(c) for c in pipe.classes_]

    topic_fitted = fit_nmf_topics(texts, n_topics=3, min_df=2, random_state=42)
    topic_model = TopicModelService(Settings().topic_model_artifact_path)
    topic_model.vectorizer = topic_fitted["vectorizer"]
    topic_model.nmf = topic_fitted["nmf"]
    topic_model.summary = topic_fitted["summary"]

    with TestClient(app) as tc:
        tc.app.state.classifier = classifier
        tc.app.state.topic_model = topic_model
        tc.app.state.llm_analyzer = _MockLLMAnalyzer(configured=True)
        yield tc


def test_health_endpoint(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["classifier_loaded"] is True
    assert body["topic_model_loaded"] is True


def test_predict_endpoint_and_validation(client: TestClient):
    resp = client.post("/api/predict", json={"text": "love this comfortable dress"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "ml_model"
    assert body["predicted_sentiment"] in {"negative", "neutral", "positive"}
    assert "probabilities" in body

    bad = client.post("/api/predict", json={"text": "   "})
    assert bad.status_code == 422


def test_predict_batch_endpoint(client: TestClient):
    resp = client.post("/api/predict-batch", json={"texts": ["awful fabric", "amazing quality"]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_topics_endpoint(client: TestClient):
    resp = client.get("/api/topics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_topics"] == 3
    assert len(body["topics"]) == 3


def test_summarize_endpoint_mocked(client: TestClient):
    resp = client.post("/api/summarize", json={"reviews": ["Love the soft fabric!"]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "llm_generated"
    assert body["summary"]["positive_themes"] == ["Comfort"]


def test_summarize_endpoint_unconfigured_returns_503(client: TestClient):
    client.app.state.llm_analyzer = _MockLLMAnalyzer(configured=False)
    resp = client.post("/api/summarize", json={"reviews": ["Love it!"]})
    assert resp.status_code == 503


def test_validate_csv_endpoint(client: TestClient):
    csv_bytes = b"review,rating\nGreat item,5\nBad fit,1\n,3\n"
    resp = client.post(
        "/api/validate-csv",
        files={"file": ("test.csv", BytesIO(csv_bytes), "text/csv")},
        data={"text_column": "review", "label_column": "rating"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_rows"] == 3
    assert body["valid_rows"] == 2
    assert body["missing_text_rows"] == 1


def test_validate_csv_rejects_non_csv(client: TestClient):
    resp = client.post(
        "/api/validate-csv",
        files={"file": ("notes.txt", BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == 400
