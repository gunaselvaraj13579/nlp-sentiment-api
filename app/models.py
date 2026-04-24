from pydantic import BaseModel, Field
from typing import List

class TextInput(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=512,
        description="Input text to analyze",
        examples=["I love working with machine learning models!"]
    )

class SentimentResponse(BaseModel):
    text: str
    label: str
    confidence: float

class EntityItem(BaseModel):
    entity: str
    word: str
    confidence: float

class NERResponse(BaseModel):
    text: str
    entities: List[EntityItem]