from fastapi import APIRouter, HTTPException
from app.models import TextInput, SentimentResponse
from app.pipeline import ml_pipeline
import logging

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/analyze",
    tags=["Sentiment Analysis"]
)

@router.post("/sentiment", response_model=SentimentResponse)
def analyze_sentiment(payload: TextInput):
    try:
        logger.info(f"Sentiment request received for text: {payload.text[:50]}...")
        result = ml_pipeline.analyze_sentiment(payload.text)
        return SentimentResponse(
            text=payload.text,
            label=result["label"],
            confidence=result["confidence"]
        )
    except RuntimeError as e:
        logger.error(f"Model error: {e}")
        raise HTTPException(status_code=503, detail="Model not available. Try again shortly.")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error.")