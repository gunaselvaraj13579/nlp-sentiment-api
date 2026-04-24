from fastapi import APIRouter, HTTPException
from app.models import TextInput, NERResponse, EntityItem
from app.pipeline import ml_pipeline
import logging

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/analyze",
    tags=["Named Entity Recognition"]
)

@router.post("/entities", response_model=NERResponse)
def analyze_entities(payload: TextInput):
    try:
        logger.info(f"NER request received for text: {payload.text[:50]}...")
        results = ml_pipeline.analyze_entities(payload.text)
        entities = [EntityItem(**e) for e in results]
        return NERResponse(
            text=payload.text,
            entities=entities
        )
    except RuntimeError as e:
        logger.error(f"Model error: {e}")
        raise HTTPException(status_code=503, detail="Model not available. Try again shortly.")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error.")