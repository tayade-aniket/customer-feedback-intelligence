"""FastAPI application entry point for Customer Feedback Intelligence."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.feedback import router as feedback_router
from app.config import get_settings
from app.services.classifier import SentimentClassifierService
from app.services.llm_analyzer import GeminiFeedbackAnalyzer
from app.services.topic_model import TopicModelService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load persisted ML and topic models once at server startup."""
    settings = get_settings()
    classifier = SentimentClassifierService(settings.classifier_artifact_path)
    classifier.load()

    topic_model = TopicModelService(settings.topic_model_artifact_path)
    topic_model.load()

    llm_analyzer = GeminiFeedbackAnalyzer(settings)

    app.state.settings = settings
    app.state.classifier = classifier
    app.state.topic_model = topic_model
    app.state.llm_analyzer = llm_analyzer
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        description=(
            "API for sentiment classification (TF-IDF + Logistic Regression), "
            "topic discovery (TF-IDF + NMF), and structured LLM feedback summaries."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # Local Streamlit dashboard accesses this API over localhost.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(feedback_router)

    @app.get("/", tags=["root"])
    def root():
        return {
            "service": settings.app_name,
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
