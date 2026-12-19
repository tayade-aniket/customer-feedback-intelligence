"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for the Customer Feedback Intelligence app."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Customer Feedback Intelligence"
    app_env: str = "development"
    api_base_url: str = "http://127.0.0.1:8000"

    # Single LLM provider (Google Gemini API)
    llm_api_key: Optional[str] = Field(default=None, alias="LLM_API_KEY")
    llm_model: str = Field(default="gemini-3.5-flash-lite", alias="LLM_MODEL")
    llm_input_cost_per_1m: float = Field(default=0.10, alias="LLM_INPUT_COST_PER_1M")
    llm_output_cost_per_1m: float = Field(default=0.40, alias="LLM_OUTPUT_COST_PER_1M")
    max_sample_reviews_for_llm: int = Field(default=40, alias="MAX_SAMPLE_REVIEWS_FOR_LLM")

    random_seed: int = 42

    # Project paths
    data_raw_dir: Path = BASE_DIR / "data" / "raw"
    data_processed_dir: Path = BASE_DIR / "data" / "processed"
    models_dir: Path = BASE_DIR / "models"
    reports_dir: Path = BASE_DIR / "reports"

    classifier_artifact_path: Path = BASE_DIR / "models" / "sentiment_classifier.joblib"
    topic_model_artifact_path: Path = BASE_DIR / "models" / "topic_model.joblib"
    default_dataset_path: Path = BASE_DIR / "data" / "raw" / "womens_clothing_reviews.csv"
    metrics_json_path: Path = BASE_DIR / "reports" / "metrics.json"
    topic_report_json_path: Path = BASE_DIR / "reports" / "topic_summary.json"
    comparison_json_path: Path = BASE_DIR / "reports" / "ml_vs_llm_comparison.json"

    @property
    def is_llm_configured(self) -> bool:
        """Return True when a non-placeholder API key is configured."""
        if not self.llm_api_key:
            return False
        key = self.llm_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
