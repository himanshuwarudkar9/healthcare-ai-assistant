"""
rag.py
Core RAG pipeline: retrieve context → assess confidence → generate answer.
"""

import logging
from typing import Dict, Any, List

from app.embeddings import similarity_search
from app.llm import generate_answer
from app.config import (
    TOP_K,
    CONFIDENCE_HIGH_THRESHOLD,
    CONFIDENCE_MED_THRESHOLD,
    NO_ANSWER_THRESHOLD,
)

logger = logging.getLogger(__name__)

NO_ANSWER_RESPONSE = "I could not find this information in the provided documents."


def assess_confidence(distances: List[float]) -> str:
    """
    Compute confidence level from ChromaDB cosine distances.
    Distance 0 = identical, distance 1 = completely different.
    """
    if not distances:
        return "low"
    best = min(distances)
    if best <= CONFIDENCE_HIGH_THRESHOLD:
        return "high"
    elif best <= CONFIDENCE_MED_THRESHOLD:
        return "medium"
    else:
        return "low"


def build_context(hits: List[Dict[str, Any]]) -> str:
    """Concatenate retrieved chunks into a single context string."""
    parts = []
    for i, hit in enumerate(hits, 1):
        parts.append(f"[Source {i}: {hit['filename']}]\n{hit['text']}")
    return "\n\n---\n\n".join(parts)


def ask(question: str) -> Dict[str, Any]:
    """
    Full RAG pipeline for a single question.
    Returns structured response with answer, sources, and confidence.
    """
    logger.info(f"RAG pipeline invoked for question: '{question[:100]}'")

    # Step 1: Retrieve relevant chunks
    hits = similarity_search(question, k=TOP_K)

    if not hits:
        logger.warning("No chunks found in vector store. Has ingestion been run?")
        return {
            "answer": "The knowledge base is empty. Please run /ingest first.",
            "sources": [],
            "confidence": "low",
        }

    # Step 2: Assess confidence before hitting the LLM
    distances = [h["distance"] for h in hits]
    confidence = assess_confidence(distances)

    if confidence == "low" and min(distances) >= NO_ANSWER_THRESHOLD:
        logger.info(f"Confidence too low (best distance={min(distances):.3f}), skipping LLM call")
        return {
            "answer": NO_ANSWER_RESPONSE,
            "sources": [],
            "confidence": "low",
        }

    # Step 3: Build context and generate answer
    context = build_context(hits)
    answer = generate_answer(question, context)

    if not answer:
        return {
            "answer": NO_ANSWER_RESPONSE,
            "sources": [],
            "confidence": "low",
        }

    # Step 4: Build source citations
    sources = [
        {
            "document": h["filename"],
            "chunk": h["text"][:300] + ("..." if len(h["text"]) > 300 else ""),
            "relevance_score": round(1 - h["distance"], 4),
        }
        for h in hits
    ]

    logger.info(f"RAG response generated — confidence: {confidence}, sources: {len(sources)}")
    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
    }
