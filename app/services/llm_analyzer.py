"""Single-provider LLM feedback analysis using the Google Gemini API.

Uses the current ``google-genai`` SDK (``client.interactions.create``) with
structured JSON output validated strictly by Pydantic.

Key engineering guardrails:
- API key is read server-side from environment variables only (never exposed).
- Reviews are sampled up to ``max_reviews`` to control token usage and cost.
- Prompts instruct the model not to invent complaints and to quote review IDs.
- Suggested actions are explicitly framed as recommendations, not facts.
- Invalid or ambiguous sentiment outputs are recorded as ``"invalid"`` rather
  than silently corrected during evaluation.
"""

import json
import time
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from app.config import Settings
from app.schemas.feedback import LLMFeedbackSummary, LLMSentimentResult


VALID_SENTIMENTS = {"negative", "neutral", "positive"}


class LLMNotConfiguredError(RuntimeError):
    """Raised when an LLM call is attempted without a valid API key."""


class LLMAnalysisError(RuntimeError):
    """Raised when the LLM API call fails or returns unusable output."""


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    """Estimate API call cost in USD from token counts and configured pricing."""
    cost = (input_tokens / 1_000_000.0) * input_cost_per_1m + (
        output_tokens / 1_000_000.0
    ) * output_cost_per_1m
    return round(cost, 6)


def sample_reviews_for_summary(
    reviews: List[str],
    review_ids: Optional[List[str]] = None,
    max_reviews: int = 40,
    max_chars_per_review: int = 450,
) -> List[Tuple[str, str]]:
    """Deterministically sample and truncate reviews to keep token usage bounded."""
    if not reviews:
        return []

    if review_ids is None or len(review_ids) != len(reviews):
        ids = [f"R{i + 1}" for i in range(len(reviews))]
    else:
        ids = [str(rid) for rid in review_ids]

    clean_pairs = [
        (rid, str(text).strip())
        for rid, text in zip(ids, reviews)
        if text is not None and str(text).strip()
    ]
    if len(clean_pairs) <= max_reviews:
        selected = clean_pairs
    else:
        # Evenly spaced sampling avoids taking only the first rows of a sorted file.
        step = len(clean_pairs) / max_reviews
        selected = [clean_pairs[int(i * step)] for i in range(max_reviews)]

    return [(rid, txt[:max_chars_per_review]) for rid, txt in selected]


def _extract_usage_tokens(interaction: Any, fallback_input_text: str, fallback_output_text: str) -> Tuple[int, int, bool]:
    """Return (input_tokens, output_tokens, is_exact).

    Uses SDK usage metadata when available; otherwise approximates at ~4 chars/token.
    """
    usage = getattr(interaction, "usage", None)
    if usage is not None:
        in_tok = getattr(usage, "total_input_tokens", None) or getattr(usage, "input_tokens", None)
        out_tok = getattr(usage, "total_output_tokens", None) or getattr(usage, "output_tokens", None)
        if in_tok is not None and out_tok is not None:
            return int(in_tok), int(out_tok), True

    approx_in = max(1, len(fallback_input_text) // 4)
    approx_out = max(1, len(fallback_output_text) // 4)
    return approx_in, approx_out, False


def build_summary_prompt(sampled_pairs: List[Tuple[str, str]]) -> str:
    """Build a grounded summarization prompt that minimizes hallucination risk."""
    review_lines = [f"[{rid}] {text}" for rid, text in sampled_pairs]
    reviews_block = "\n".join(review_lines)

    return (
        "You are a careful customer feedback analyst.\n"
        "Analyze ONLY the customer reviews provided below. Do NOT invent complaints, "
        "products, numbers, or causes that are not explicitly present in these reviews.\n\n"
        "Requirements:\n"
        "1. overall_summary: Brief neutral overview grounded strictly in the reviews.\n"
        "2. positive_themes: Recurring strengths actually praised by customers.\n"
        "3. negative_themes: Recurring complaints actually mentioned by customers.\n"
        "4. suggested_actions: Practical recommendations clearly phrased as suggestions "
        "(e.g., 'Consider reviewing...') rather than verified facts.\n"
        "5. supporting_examples: 3 to 6 short verbatim excerpts copied from the reviews "
        "below, each with its exact review_id (e.g., R1) and sentiment.\n\n"
        f"Customer reviews ({len(sampled_pairs)} sampled):\n"
        f"{reviews_block}"
    )


def build_sentiment_prompt(review_text: str) -> str:
    """Build a concise single-review sentiment classification prompt."""
    return (
        "Classify the sentiment of the customer review below into exactly one of: "
        "negative, neutral, positive.\n"
        "- Use 'negative' for clear dissatisfaction (equivalent to 1-2 stars).\n"
        "- Use 'neutral' for mixed or lukewarm feedback (equivalent to 3 stars).\n"
        "- Use 'positive' for clear satisfaction (equivalent to 4-5 stars).\n"
        "Do not invent details not present in the review.\n\n"
        f"Review: {review_text[:1000]}"
    )


class GeminiFeedbackAnalyzer:
    """Wrapper around the Google Gemini API using ``google-genai``."""

    def __init__(self, settings: Settings, client: Any = None) -> None:
        self.settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.is_llm_configured:
            raise LLMNotConfiguredError(
                "LLM_API_KEY is not configured. Copy .env.example to .env and add a valid Gemini API key."
            )
        from google import genai

        self._client = genai.Client(api_key=self.settings.llm_api_key)
        return self._client

    def summarize_reviews(
        self,
        reviews: List[str],
        review_ids: Optional[List[str]] = None,
        max_reviews: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate a Pydantic-validated structured summary from a batch of reviews."""
        limit = max_reviews or self.settings.max_sample_reviews_for_llm
        sampled = sample_reviews_for_summary(reviews, review_ids=review_ids, max_reviews=limit)
        if not sampled:
            raise ValueError("At least one non-empty review is required for summarization.")

        prompt = build_summary_prompt(sampled)
        client = self._get_client()

        start = time.perf_counter()
        try:
            interaction = client.interactions.create(
                model=self.settings.llm_model,
                input=prompt,
                store=False,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": LLMFeedbackSummary.model_json_schema(),
                },
            )
        except LLMNotConfiguredError:
            raise
        except Exception as exc:
            raise LLMAnalysisError(f"Gemini API summarization failed: {exc}") from exc
        latency_ms = (time.perf_counter() - start) * 1000.0

        raw_text = getattr(interaction, "output_text", None) or ""
        try:
            summary = LLMFeedbackSummary.model_validate_json(raw_text)
        except (ValidationError, ValueError) as exc:
            raise LLMAnalysisError(
                f"LLM returned invalid structured JSON that failed Pydantic validation: {exc}"
            ) from exc

        in_tok, out_tok, tokens_exact = _extract_usage_tokens(interaction, prompt, raw_text)
        cost_usd = estimate_cost_usd(
            in_tok,
            out_tok,
            self.settings.llm_input_cost_per_1m,
            self.settings.llm_output_cost_per_1m,
        )

        # Compute simple evidence support check: does each cited review_id exist?
        valid_ids = {rid for rid, _ in sampled}
        review_lookup = {rid: txt.lower() for rid, txt in sampled}
        supported_count = 0
        for ex in summary.supporting_examples:
            rid_match = ex.review_id in valid_ids
            excerpt_norm = ex.excerpt.strip().lower()[:40]
            text_match = bool(excerpt_norm) and rid_match and (excerpt_norm in review_lookup[ex.review_id])
            if rid_match and (text_match or len(ex.excerpt.strip()) == 0):
                supported_count += 1
        total_examples = len(summary.supporting_examples)
        evidence_rate = round(supported_count / total_examples, 4) if total_examples > 0 else 0.0

        return {
            "model_used": self.settings.llm_model,
            "reviews_analyzed": len(sampled),
            "total_reviews_submitted": len(reviews),
            "latency_ms": round(latency_ms, 2),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "tokens_exact": tokens_exact,
            "estimated_cost_usd": cost_usd,
            "evidence_support_rate": evidence_rate,
            "summary": summary,
        }

    def classify_sentiment(self, review_text: str) -> Dict[str, Any]:
        """Classify a single review's sentiment using the LLM.

        Invalid or unexpected outputs are recorded honestly as ``"invalid"``
        instead of silently rewriting them to a valid class.
        """
        prompt = build_sentiment_prompt(review_text)
        client = self._get_client()

        start = time.perf_counter()
        try:
            interaction = client.interactions.create(
                model=self.settings.llm_model,
                input=prompt,
                store=False,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": LLMSentimentResult.model_json_schema(),
                },
            )
        except LLMNotConfiguredError:
            raise
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            return {
                "predicted_sentiment": "invalid",
                "brief_reason": "",
                "valid_output": False,
                "error": str(exc),
                "latency_ms": round(latency_ms, 2),
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": 0.0,
            }

        latency_ms = (time.perf_counter() - start) * 1000.0
        raw_text = getattr(interaction, "output_text", None) or ""
        in_tok, out_tok, _ = _extract_usage_tokens(interaction, prompt, raw_text)
        cost_usd = estimate_cost_usd(
            in_tok,
            out_tok,
            self.settings.llm_input_cost_per_1m,
            self.settings.llm_output_cost_per_1m,
        )

        # Strictly validate without silently coercing ambiguous labels.
        try:
            payload = json.loads(raw_text)
            parsed = LLMSentimentResult.model_validate(payload)
            label = parsed.sentiment.strip().lower()
            if label not in VALID_SENTIMENTS:
                raise ValueError(f"Unsupported sentiment label: {label}")
            return {
                "predicted_sentiment": label,
                "brief_reason": parsed.brief_reason,
                "valid_output": True,
                "error": None,
                "latency_ms": round(latency_ms, 2),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "estimated_cost_usd": cost_usd,
            }
        except (ValueError, ValidationError, TypeError) as exc:
            return {
                "predicted_sentiment": "invalid",
                "brief_reason": "",
                "valid_output": False,
                "error": f"Invalid LLM output: {exc}",
                "latency_ms": round(latency_ms, 2),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "estimated_cost_usd": cost_usd,
            }
