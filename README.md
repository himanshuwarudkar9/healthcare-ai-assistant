# Healthcare AI Assistant

A production-ready RAG-powered healthcare assistant that answers questions from a curated set of healthcare policy documents using **Google Gemini (free tier)** + **ChromaDB** + **FastAPI**.

---

## Architecture

```
User Question
      │
      ▼
┌─────────────┐
│ Agent Router │  ◄── Intent classification (appointment vs. knowledge)
└──────┬──────┘
       │
  ┌────┴────┐
  │         │
  ▼         ▼
RAG      Mock Tool
Pipeline  (Appointments)
  │
  ├── Embedding (sentence-transformers)
  ├── ChromaDB similarity search (top-k=3)
  ├── Confidence scoring (cosine distance)
  └── Gemini 1.5 Flash (grounded generation)
       │
       ▼
  JSON Response
  { answer, sources, confidence, intent }
```

---

## Tech Stack

| Component        | Choice                              | Reason                                       |
|------------------|-------------------------------------|----------------------------------------------|
| LLM              | Google Gemini 1.5 Flash             | Free tier, fast, strong instruction-following |
| Embeddings       | `all-MiniLM-L6-v2`                  | Free, runs locally, strong semantic search   |
| Vector Database  | ChromaDB (persistent)               | No infra needed, cosine similarity built-in  |
| API Framework    | FastAPI                             | Auto docs, async, type-safe                  |
| Agent Framework  | Custom router + LangChain utilities | Lightweight, easy to explain, no overhead    |

---

## Dataset

Six synthetic healthcare documents in `/data/`:

| File | Topic |
|------|-------|
| `patient_discharge_instructions.txt` | Post-discharge care, wound care, emergency signs |
| `appointment_scheduling_policy.txt` | Booking methods, departments, cancellation policy |
| `insurance_eligibility_faq.txt` | Coverage, copays, deductibles, prior auth, Medicaid |
| `hipaa_privacy_guidelines.txt` | PHI definition, patient rights, breach notification |
| `medication_refill_policy.txt` | Refill process, controlled substances, telehealth refills |
| `telehealth_consultation_guidelines.txt` | Eligible conditions, tech requirements, prescriptions |

> **No real patient data or PHI is used.** All documents are synthetic.

---

## System Prompt

```
You are a professional healthcare assistant for General Care Hospital.
Your role is to answer patient and staff questions based ONLY on the provided context documents.

STRICT RULES:
1. Answer ONLY from the provided context. Do not use any external knowledge.
2. If the context does not contain enough information, respond with exactly:
   "I could not find this information in the provided documents."
3. Never provide a medical diagnosis or treatment recommendations beyond the documents.
4. Keep answers clear, professional, and concise.
5. For emergency symptoms, always direct the patient to call 911 or go to the ER.

Context: {context}
Question: {question}
```

---

## Quick Start

### 1. Clone and setup

```bash
git clone <repo-url>
cd healthcare-ai-assistant
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

Get your free Gemini API key at: https://aistudio.google.com/app/apikey

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Ingest documents

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{}'
```

### 5. Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Can a patient request a medication refill through telehealth?"}'
```

---

## Docker

### Build and run

```bash
docker build -t healthcare-ai .
docker run -p 8000:8000 --env-file .env healthcare-ai
```

### Docker Compose (recommended)

```bash
docker compose up --build
```

---

## API Reference

### `GET /health`

```json
{
  "status": "healthy",
  "service": "Healthcare AI Assistant",
  "vector_store_chunks": 84,
  "ready": true
}
```

### `POST /ingest`

**Request:**
```json
{}
```

**Response:**
```json
{
  "status": "success",
  "documents_ingested": 6,
  "chunks_stored": 84,
  "filenames": ["patient_discharge_instructions.txt", "..."],
  "message": "Successfully ingested 6 documents into 84 chunks."
}
```

### `POST /ask`

**Request:**
```json
{
  "question": "Can a patient request a medication refill through telehealth?"
}
```

**Response:**
```json
{
  "answer": "Yes, patients can request medication refills through telehealth if the medication is already prescribed and does not require an in-person evaluation...",
  "sources": [
    {
      "document": "medication_refill_policy.txt",
      "chunk": "Medication refill requests may be reviewed and approved during telehealth visits under the following conditions...",
      "relevance_score": 0.88
    }
  ],
  "confidence": "high",
  "intent": "knowledge_retrieval",
  "tool_used": "rag_pipeline"
}
```

**When information is not found:**
```json
{
  "answer": "I could not find this information in the provided documents.",
  "sources": [],
  "confidence": "low",
  "intent": "knowledge_retrieval",
  "tool_used": "rag_pipeline"
}
```

**Appointment booking (agentic tool):**
```json
{
  "question": "Can I book a cardiology appointment for Monday?"
}
```
```json
{
  "answer": "I can check mock appointment availability for Cardiology.\n\nAvailable slots:\n  • Monday, January 15, 2024: 9:00 AM, 11:00 AM, 2:00 PM\n\nTo confirm a booking, please call 1-800-SCHEDULE or use the Patient Portal.",
  "sources": [],
  "confidence": "high",
  "intent": "appointment_booking",
  "tool_used": "check_available_slots"
}
```

---

## Sample Questions & Answers

| Question | Expected Behaviour |
|---|---|
| Can I get a medication refill via telehealth? | RAG — answers from medication policy |
| What are the signs of wound infection after discharge? | RAG — answers from discharge instructions |
| Does my insurance require a referral for specialists? | RAG — answers from insurance FAQ |
| What rights do I have under HIPAA? | RAG — answers from HIPAA guidelines |
| Can I book a neurology appointment for Thursday? | Agent → mock scheduling tool |
| What is the cure for cancer? | Returns "I could not find this information..." |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Confidence Scoring

Confidence is derived from ChromaDB cosine distance (0 = identical, 1 = unrelated):

| Confidence | Distance Range | Meaning |
|---|---|---|
| `high` | ≤ 0.35 | Strong semantic match found |
| `medium` | 0.35 – 0.60 | Partial match, answer may be approximate |
| `low` | > 0.60 | Weak match — LLM may still attempt if < 0.85 |
| *(no LLM call)* | ≥ 0.85 | No useful context found — returns "not found" |

---

## Agentic Workflow

```
Question received
       │
       ▼
Is it appointment-related?
  (keywords: book, schedule, appointment, slot, cardiology, etc.)
       │
  YES ─┤──► check_available_slots(department, days_ahead)
       │         └── Returns mock available dates and times
  NO  ─┤──► RAG Pipeline
             └── ChromaDB → Gemini → Grounded answer
```

---

## Limitations & Future Improvements

**Current Limitations:**
- No multi-turn conversation memory (stateless)
- Chunk boundary splits may break mid-sentence context
- Confidence scoring is heuristic, not calibrated
- Appointment tool is mock-only (no real scheduling system)
- Single-language support (English only)

**Future Improvements:**
- Add conversation history / session management
- Hybrid search: combine BM25 keyword + vector search for better recall
- Re-ranking layer (cross-encoder) for better precision
- Production LLM: swap to on-premise Ollama/Mistral for full PHI compliance
- Real EHR/scheduling system integration
- Multi-language support
- Evaluation pipeline with RAGAS metrics

---

## PHI & Healthcare Compliance Notes

- No real patient data is used anywhere in this prototype
- In production: all PHI must be encrypted at rest and in transit
- LLM calls must not include real patient identifiers
- Audit logs required for all PHI access (HIPAA §164.312)
- Consider on-premise LLM (Ollama + Mistral) to ensure PHI never leaves the network
- Business Associate Agreement (BAA) required with any cloud LLM provider

---

## Project Structure

```
healthcare-ai-assistant/
├── app/
│   ├── main.py          # FastAPI app + endpoints
│   ├── rag.py           # RAG pipeline (retrieve + generate)
│   ├── embeddings.py    # Chunking, embedding, ChromaDB
│   ├── llm.py           # Gemini LLM integration
│   ├── agent.py         # Intent router + mock tools
│   └── config.py        # Settings, prompts, env vars
├── data/                # Synthetic healthcare documents
├── vector_store/        # ChromaDB persistent storage
├── tests/
│   └── test_api.py      # Pytest test suite
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```
