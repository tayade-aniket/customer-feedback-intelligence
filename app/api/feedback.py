"""FastAPI routes for Customer Feedback Intelligence."""

import json
from typing import Any, Dict, List

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.schemas.feedback import (
    BatchPredictionResponse,
    BatchPredictRequest,
    CompareRequest,
    DatasetValidationSummary,
    HealthResponse,
    PredictRequest,
    PredictionResponse,
    SummarizeRequest,
    SummarizeResponse,
    TopicInfo,
    TopicsResponse,
)
from app.services.evaluation import compare_ml_and_llm
from app.services.llm_analyzer import LLMAnalysisError, LLMNotConfiguredError
from app.utils.validation import load_csv_safely, suggest_column, COMMON_TEXT_COLUMNS, validate_dataset


router = APIRouter(prefix="/api", tags=["feedback"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service readiness and model availability."""
    settings = request.app.state.settings
    classifier = request.app.state.classifier
    topic_model = request.app.state.topic_model
    return HealthResponse(
        status="ok",
        classifier_loaded=classifier.is_loaded,
        topic_model_loaded=topic_model.is_loaded,
        llm_configured=settings.is_llm_configured,
        llm_model=settings.llm_model,
    )


@router.post("/predict", response_model=PredictionResponse)
def predict_sentiment(payload: PredictRequest, request: Request) -> PredictionResponse:
    """Predict sentiment for a single review using the TF-IDF + Logistic Regression model."""
    classifier = request.app.state.classifier
    if not classifier.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="ML classifier is not loaded. Run scripts/train_classifier.py first.",
        )
    result = classifier.predict_one(payload.text)
    return PredictionResponse(
        predicted_sentiment=result.predicted_sentiment,
        probabilities=result.probabilities,
        confidence=result.confidence,
        latency_ms=result.latency_ms,
        model_version=result.model_version,
    )


@router.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_sentiment_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictionResponse:
    """Predict sentiment for a batch of reviews (up to 500 per request)."""
    classifier = request.app.state.classifier
    if not classifier.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="ML classifier is not loaded. Run scripts/train_classifier.py first.",
        )
    cleaned_inputs = [t.strip() for t in payload.texts if t and t.strip()]
    if not cleaned_inputs:
        raise HTTPException(status_code=400, detail="No non-empty review texts provided.")

    results, total_ms = classifier.predict_batch(cleaned_inputs)
    items = [
        PredictionResponse(
            predicted_sentiment=r.predicted_sentiment,
            probabilities=r.probabilities,
            confidence=r.confidence,
            latency_ms=r.latency_ms,
            model_version=r.model_version,
        )
        for r in results
    ]
    return BatchPredictionResponse(
        count=len(items),
        predictions=items,
        total_latency_ms=total_ms,
    )


@router.get("/topics", response_model=TopicsResponse)
def get_topics(request: Request) -> TopicsResponse:
    """Return discovered NMF topics and representative customer reviews."""
    topic_model = request.app.state.topic_model
    if not topic_model.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Topic model is not loaded. Run scripts/run_topic_analysis.py first.",
        )
    summary = topic_model.summary
    topics_raw = summary.get("topics", [])
    topics = [
        TopicInfo(
            topic_id=t["topic_id"],
            auto_label=t["auto_label"],
            top_terms=t["top_terms"],
            document_count=t["document_count"],
            share_pct=t["share_pct"],
            representative_reviews=t["representative_reviews"],
        )
        for t in topics_raw
    ]
    return TopicsResponse(n_topics=len(topics), topics=topics)


@router.post("/summarize", response_model=SummarizeResponse)
def summarize_feedback(payload: SummarizeRequest, request: Request) -> SummarizeResponse:
    """Generate a Pydantic-validated structured summary using the configured LLM API."""
    llm_analyzer = request.app.state.llm_analyzer
    try:
        result = llm_analyzer.summarize_reviews(
            reviews=payload.reviews,
            review_ids=payload.review_ids,
            max_reviews=payload.max_reviews,
        )
    except LLMNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMAnalysisError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return SummarizeResponse(
        model_used=result["model_used"],
        reviews_analyzed=result["reviews_analyzed"],
        total_reviews_submitted=result["total_reviews_submitted"],
        latency_ms=result["latency_ms"],
        estimated_cost_usd=result["estimated_cost_usd"],
        summary=result["summary"],
    )


@router.post("/validate-csv", response_model=DatasetValidationSummary)
async def validate_uploaded_csv(
    file: UploadFile = File(...),
    text_column: str = Form(default=""),
    label_column: str = Form(default=""),
    date_column: str = Form(default=""),
) -> DatasetValidationSummary:
    """Validate an uploaded CSV file and report quality checks."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    try:
        df = load_csv_safely(content)
        chosen_text = text_column.strip() or suggest_column(list(df.columns), COMMON_TEXT_COLUMNS) or df.columns[0]
        chosen_label = label_column.strip() or None
        chosen_date = date_column.strip() or None
        _, summary = validate_dataset(
            df,
            text_column=chosen_text,
            label_column=chosen_label,
            date_column=chosen_date,
            filename=file.filename,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return summary


@router.get("/metrics")
def get_evaluation_metrics(request: Request) -> Dict[str, Any]:
    """Return actual saved evaluation, leakage audit, topic, and comparison reports."""
    settings = request.app.state.settings
    payload: Dict[str, Any] = {}

    for key, path in [
        ("classifier", settings.metrics_json_path),
        ("topics", settings.topic_report_json_path),
        ("comparison", settings.comparison_json_path),
        ("leakage_audit", settings.reports_dir / "leakage_audit.json"),
    ]:
        if path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                payload[key] = json.load(handle)
        else:
            payload[key] = None

    return payload


@router.post("/compare")
def run_live_comparison(payload: CompareRequest, request: Request) -> Dict[str, Any]:
    """Compare ML baseline vs LLM on a supplied batch of labeled examples."""
    classifier = request.app.state.classifier
    llm_analyzer = request.app.state.llm_analyzer
    if not classifier.is_loaded:
        raise HTTPException(status_code=503, detail="ML classifier is not loaded.")
    if not request.app.state.settings.is_llm_configured:
        raise HTTPException(
            status_code=503,
            detail="LLM_API_KEY is not configured. Add it to .env to run live ML vs LLM comparisons.",
        )
    return compare_ml_and_llm(payload.texts, payload.labels, classifier, llm_analyzer)
