# NLP Sentiment & Entity Recognition API

A production-style REST API for Natural Language Processing tasks, built with FastAPI and HuggingFace Transformers. Supports real-time sentiment analysis and named entity recognition (NER) via clean, documented endpoints.

---

## Why I Built This

Most NLP demos stop at a Jupyter notebook. This project goes further — the models are served via a proper REST API, containerized with Docker, and covered with automated tests. The goal was to build something closer to how NLP is actually deployed in production environments.

---

## Features

- **Sentiment Analysis** — classifies text as POSITIVE or NEGATIVE with a confidence score
- **Named Entity Recognition** — extracts people, locations, and organizations from text
- **Auto-loaded models** — models load once at startup using FastAPI lifespan, not on every request
- **Input validation** — Pydantic schemas reject malformed requests before they reach the model
- **Health check endpoint** — confirms model availability at `/health`
- **Interactive docs** — Swagger UI available at `/docs`
- **Dockerized** — runs in a container with a single command
- **8 automated tests** — covering happy paths, edge cases, and error handling

---

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI |
| ML Models | HuggingFace Transformers |
| Sentiment Model | distilbert-base-uncased-finetuned-sst-2-english |
| NER Model | dslim/bert-base-NER |
| Validation | Pydantic v2 |
| Testing | Pytest + HTTPX |
| Containerization | Docker |

---

## Project Structure