from transformers import pipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelPipeline:
    def __init__(self):
        self.sentiment_model = None
        self.ner_model = None

    def load(self):
        logger.info("Loading sentiment model...")
        self.sentiment_model = pipeline(
            task="text-classification",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            truncation=True,
            max_length=512
        )
        logger.info("Sentiment model loaded.")

        logger.info("Loading NER model...")
        self.ner_model = pipeline(
            task="ner",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple"
        )
        logger.info("NER model loaded.")

    def analyze_sentiment(self, text: str) -> dict:
        if not self.sentiment_model:
            raise RuntimeError("Sentiment model not loaded.")
        result = self.sentiment_model(text)[0]
        return {
            "label": result["label"],
            "confidence": round(result["score"], 4)
        }

    def analyze_entities(self, text: str) -> list:
        if not self.ner_model:
            raise RuntimeError("NER model not loaded.")
        results = self.ner_model(text)
        return [
            {
                "entity": r["entity_group"],
                "word": r["word"],
                "confidence": round(r["score"], 4)
            }
            for r in results
        ]

# Single shared instance across the app
ml_pipeline = ModelPipeline()