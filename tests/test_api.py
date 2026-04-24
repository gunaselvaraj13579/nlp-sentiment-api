import pytest
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c

def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"]["sentiment"] == True
    assert data["models_loaded"]["ner"] == True

def test_sentiment_positive(client):
    response = client.post("/analyze/sentiment", json={
        "text": "I love building AI applications!"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "POSITIVE"
    assert data["confidence"] > 0.9

def test_sentiment_negative(client):
    response = client.post("/analyze/sentiment", json={
        "text": "This is terrible and I hate it."
    })
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "NEGATIVE"
    assert data["confidence"] > 0.9

def test_sentiment_empty_text(client):
    response = client.post("/analyze/sentiment", json={
        "text": ""
    })
    assert response.status_code == 422

def test_sentiment_too_long(client):
    response = client.post("/analyze/sentiment", json={
        "text": "a" * 513
    })
    assert response.status_code == 422

def test_ner_detects_entities(client):
    response = client.post("/analyze/entities", json={
        "text": "Guna Selvaraj is based in Heidelberg, Germany."
    })
    assert response.status_code == 200
    data = response.json()
    assert len(data["entities"]) > 0
    entity_types = [e["entity"] for e in data["entities"]]
    assert any(t in entity_types for t in ["PER", "LOC", "ORG"])

def test_ner_no_entities(client):
    response = client.post("/analyze/entities", json={
        "text": "the cat sat on the mat"
    })
    assert response.status_code == 200
    assert isinstance(response.json()["entities"], list)