from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.pipeline import ml_pipeline
from app.routers import sentiment, ner
import logging

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models once at startup
    logger.info("Starting up — loading ML models...")
    ml_pipeline.load()
    logger.info("Models ready. API is live.")
    yield
    # Cleanup on shutdown
    logger.info("Shutting down.")

app = FastAPI(
    title="NLP Sentiment & NER API",
    description=(
        "A production-style REST API for NLP tasks including "
        "sentiment analysis and named entity recognition, "
        "powered by HuggingFace Transformers."
    ),
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(sentiment.router)
app.include_router(ner.router)

@app.get("/", tags=["Health"])
def root():
    return {
        "status": "running",
        "message": "NLP API is live. Visit /docs for the interactive API documentation."
    }

@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "models_loaded": {
            "sentiment": ml_pipeline.sentiment_model is not None,
            "ner": ml_pipeline.ner_model is not None
        }
    }