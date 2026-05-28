"""
tests/test_api.py
Basic test suite for the Healthcare AI Assistant API.
Run with: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.main import app

client = TestClient(app)


# ── Health endpoint ───────────────────────────────────────────────────────────

def test_health_check():
    with patch("app.main.collection_count", return_value=50):
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "vector_store_chunks" in data
    assert "ready" in data


# ── Ingest endpoint ───────────────────────────────────────────────────────────

def test_ingest_success():
    mock_result = {
        "documents_ingested": 6,
        "chunks_stored": 84,
        "filenames": ["telehealth_consultation_guidelines.txt", "medication_refill_policy.txt"],
    }
    with patch("app.main.ingest_documents", return_value=mock_result):
        response = client.post("/ingest", json={})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["documents_ingested"] == 6
    assert data["chunks_stored"] == 84


def test_ingest_directory_not_found():
    with patch("app.main.ingest_documents", side_effect=FileNotFoundError("Directory not found")):
        response = client.post("/ingest", json={"data_dir": "/nonexistent"})
    assert response.status_code == 404


def test_ingest_empty_directory():
    with patch("app.main.ingest_documents", side_effect=ValueError("No documents found")):
        response = client.post("/ingest", json={})
    assert response.status_code == 400


# ── Ask endpoint ──────────────────────────────────────────────────────────────

def test_ask_rag_question():
    mock_result = {
        "answer": "Yes, patients can request medication refills through telehealth.",
        "sources": [{"document": "telehealth_consultation_guidelines.txt", "chunk": "Refills may be reviewed...", "relevance_score": 0.87}],
        "confidence": "high",
        "intent": "knowledge_retrieval",
        "tool_used": "rag_pipeline",
    }
    with patch("app.main.handle_question", return_value=mock_result):
        response = client.post("/ask", json={"question": "Can I get a medication refill via telehealth?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Yes, patients can request medication refills through telehealth."
    assert data["confidence"] == "high"
    assert len(data["sources"]) == 1
    assert data["intent"] == "knowledge_retrieval"


def test_ask_appointment_question():
    mock_result = {
        "answer": "I can check mock appointment availability for Cardiology.\n\nAvailable slots:\n  • Monday, January 15, 2024: 9:00 AM, 11:00 AM",
        "sources": [],
        "confidence": "high",
        "intent": "appointment_booking",
        "tool_used": "check_available_slots",
    }
    with patch("app.main.handle_question", return_value=mock_result):
        response = client.post("/ask", json={"question": "Can I book a cardiology appointment for Monday?"})
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "appointment_booking"
    assert data["tool_used"] == "check_available_slots"


def test_ask_unknown_question():
    mock_result = {
        "answer": "I could not find this information in the provided documents.",
        "sources": [],
        "confidence": "low",
        "intent": "knowledge_retrieval",
        "tool_used": "rag_pipeline",
    }
    with patch("app.main.handle_question", return_value=mock_result):
        response = client.post("/ask", json={"question": "What is the cure for cancer?"})
    assert response.status_code == 200
    data = response.json()
    assert "could not find" in data["answer"].lower()
    assert data["confidence"] == "low"


def test_ask_empty_question():
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422  # Validation error (min_length=3)


def test_ask_too_short_question():
    response = client.post("/ask", json={"question": "Hi"})
    assert response.status_code == 422


def test_ask_llm_error():
    with patch("app.main.handle_question", side_effect=RuntimeError("LLM unavailable")):
        response = client.post("/ask", json={"question": "What are the discharge instructions?"})
    assert response.status_code == 502


# ── Agent unit tests ──────────────────────────────────────────────────────────

def test_intent_detection_appointment():
    from app.agent import is_appointment_question
    assert is_appointment_question("Can I book a cardiology appointment?") is True
    assert is_appointment_question("Schedule me for Monday") is True
    assert is_appointment_question("What are available slots?") is True


def test_intent_detection_knowledge():
    from app.agent import is_appointment_question
    assert is_appointment_question("What is HIPAA?") is False
    assert is_appointment_question("Can I get a refill via telehealth?") is False


def test_department_detection():
    from app.agent import detect_department
    assert detect_department("Book a cardiology appointment") == "cardiology"
    assert detect_department("I need a neurology consult") == "neurology"
    assert detect_department("I need to see a doctor") == "general"


# ── RAG unit tests ────────────────────────────────────────────────────────────

def test_confidence_high():
    from app.rag import assess_confidence
    assert assess_confidence([0.20, 0.35, 0.50]) == "high"


def test_confidence_medium():
    from app.rag import assess_confidence
    assert assess_confidence([0.45, 0.55, 0.70]) == "medium"


def test_confidence_low():
    from app.rag import assess_confidence
    assert assess_confidence([0.80, 0.90, 0.95]) == "low"


def test_no_answer_response():
    from app.rag import ask, NO_ANSWER_RESPONSE
    with patch("app.rag.similarity_search", return_value=[
        {"text": "Unrelated text", "filename": "doc.txt", "chunk_index": 0, "distance": 0.92}
    ]):
        result = ask("What is quantum mechanics?")
    assert result["answer"] == NO_ANSWER_RESPONSE
    assert result["confidence"] == "low"
