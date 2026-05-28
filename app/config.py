import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# ── Embedding ─────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ── Vector Store ──────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./vector_store")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "healthcare_docs")

# ── RAG ───────────────────────────────────────────────────────────────────────
DATA_DIR = os.getenv("DATA_DIR", "./data")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "3"))

# Confidence thresholds based on similarity distance (lower = more similar in ChromaDB)
CONFIDENCE_HIGH_THRESHOLD = float(os.getenv("CONFIDENCE_HIGH_THRESHOLD", "0.35"))
CONFIDENCE_MED_THRESHOLD = float(os.getenv("CONFIDENCE_MED_THRESHOLD", "0.60"))
NO_ANSWER_THRESHOLD = float(os.getenv("NO_ANSWER_THRESHOLD", "0.85"))

# ── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a professional healthcare assistant for General Care Hospital.
Your role is to answer patient and staff questions based ONLY on the provided context documents.

STRICT RULES:
1. Answer ONLY from the provided context. Do not use any external knowledge.
2. If the context does not contain enough information to answer the question, respond with exactly:
   "I could not find this information in the provided documents."
3. Never provide a medical diagnosis, treatment recommendations, or clinical advice beyond what is explicitly stated in the documents.
4. Keep answers clear, professional, and concise.
5. If the question is ambiguous, answer the most reasonable interpretation based on the context.
6. Do not speculate or infer beyond what is explicitly stated.
7. For emergency symptoms, always direct the patient to call 911 or go to the nearest emergency room.

Context Documents:
{context}

Question: {question}

Provide a helpful, accurate answer based strictly on the context above."""

# ── Agent Keywords ────────────────────────────────────────────────────────────
APPOINTMENT_KEYWORDS = [
    "appointment", "book", "schedule", "slot", "available",
    "visit", "booking", "reserve", "when can i", "next available",
    "cardiology", "dermatology", "neurology", "orthopedics",
    "pediatrics", "psychiatry", "oncology", "gynecology"
]

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
