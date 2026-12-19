"""Pydantic schemas for API requests, responses, and structured LLM outputs."""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


SentimentLabel = Literal["negative", "neutral", "positive"]


class PredictRequest(BaseModel):
    """Single review sentiment prediction request."""

    text: str = Field(..., min_length=1, max_length=10000, description="Customer review text.")

    @field_validator("text")
    @classmethod
    def strip_and_require_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Review text cannot be empty or whitespace only.")
        return cleaned


class PredictionResponse(BaseModel):
    """ML model prediction output with class probabilities."""

    source: Literal["ml_model"] = "ml_model"
    predicted_sentiment: SentimentLabel
    probabilities: Dict[str, float]
    confidence: float
    latency_ms: float
    model_version: str


class BatchPredictRequest(BaseModel):
    """Batch review sentiment prediction request."""

    texts: List[str] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Batch ML prediction output."""

    source: Literal["ml_model"] = "ml_model"
    count: int
    predictions: List[PredictionResponse]
    total_latency_ms: float


class SupportingExample(BaseModel):
    """A concrete review snippet referenced by the LLM summary."""

    review_id: str = Field(description="Identifier of the source review from the provided batch.")
    sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="Sentiment expressed in the quoted review."
    )
    excerpt: str = Field(description="Short verbatim quote copied from the source review.")


class LLMFeedbackSummary(BaseModel):
    """Structured business summary returned by the LLM (validated with Pydantic)."""

    overall_summary: str = Field(
        description="Concise factual summary grounded strictly in the supplied reviews."
    )
    positive_themes: List[str] = Field(
        default_factory=list,
        description="Recurring positive themes explicitly mentioned in the supplied reviews.",
    )
    negative_themes: List[str] = Field(
        default_factory=list,
        description="Recurring complaints or negative themes explicitly mentioned in the reviews.",
    )
    suggested_actions: List[str] = Field(
        default_factory=list,
        description="Actionable recommendations for the business (clearly labeled as suggestions, not facts).",
    )
    supporting_examples: List[SupportingExample] = Field(
        default_factory=list,
        description="Short verbatim quotes with their review_id supporting the themes above.",
    )


class SummarizeRequest(BaseModel):
    """Request payload for LLM-based feedback summarization."""

    reviews: List[str] = Field(..., min_length=1, max_length=200)
    review_ids: Optional[List[str]] = None
    max_reviews: int = Field(default=40, ge=1, le=100)


class SummarizeResponse(BaseModel):
    """API response wrapping the LLM summary with provenance metadata."""

    source: Literal["llm_generated"] = "llm_generated"
    notice: str = (
        "LLM-generated interpretation based on a sampled subset of reviews. "
        "Suggested actions are recommendations, not verified facts."
    )
    model_used: str
    reviews_analyzed: int
    total_reviews_submitted: int
    latency_ms: float
    estimated_cost_usd: Optional[float] = None
    summary: LLMFeedbackSummary


class LLMSentimentResult(BaseModel):
    """Structured response schema for single-review LLM sentiment classification."""

    sentiment: Literal["negative", "neutral", "positive"] = Field(
        description="Predicted sentiment label: negative, neutral, or positive."
    )
    brief_reason: str = Field(
        description="One short sentence explaining why this label fits the review."
    )


class TopicInfo(BaseModel):
    """Summary of a single discovered topic from NMF topic modeling."""

    topic_id: int
    auto_label: str
    top_terms: List[str]
    document_count: int
    share_pct: float
    representative_reviews: List[str]


class TopicsResponse(BaseModel):
    """Response payload for topic exploration."""

    source: Literal["topic_model_nmf"] = "topic_model_nmf"
    note: str = (
        "Topics are discovered automatically using TF-IDF + NMF. "
        "Topic modeling is exploratory and does not produce objectively correct categories."
    )
    n_topics: int
    topics: List[TopicInfo]


class DatasetValidationSummary(BaseModel):
    """Validation report produced when inspecting an uploaded CSV file."""

    filename: str
    total_rows: int
    total_columns: int
    columns: List[str]
    text_column: str
    label_column: Optional[str] = None
    date_column: Optional[str] = None
    missing_text_rows: int
    empty_or_whitespace_rows: int
    duplicate_exact_text_rows: int
    invalid_label_rows: int = 0
    valid_rows: int
    label_distribution: Dict[str, int] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class CompareRequest(BaseModel):
    """Optional request to evaluate ML vs LLM on custom labeled examples."""

    texts: List[str] = Field(..., min_length=1, max_length=100)
    labels: List[SentimentLabel] = Field(..., min_length=1, max_length=100)

    @field_validator("labels")
    @classmethod
    def check_labels_length(cls, labels: List[SentimentLabel], info) -> List[SentimentLabel]:
        texts = info.data.get("texts")
        if texts is not None and len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")
        return labels


class HealthResponse(BaseModel):
    """Backend health status."""

    status: str
    classifier_loaded: bool
    topic_model_loaded: bool
    llm_configured: bool
    llm_model: str
