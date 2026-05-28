"""
main.py
FastAPI application — Healthcare AI Assistant
Endpoints: POST /ingest, POST /ask, GET /health
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import LOG_LEVEL, DATA_DIR
from app.embeddings import ingest_documents, collection_count
from app.agent import handle_question

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
structlog.configure(
    wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(LOG_LEVEL.upper())),
)
logger = structlog.get_logger(__name__)


# ── Startup ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Healthcare AI Assistant starting up...")
    try:
        count = collection_count()
        logger.info(f"Vector store ready — {count} chunks indexed")
        if count == 0:
            logger.warning("Vector store is empty. Call POST /ingest to load documents.")
    except Exception as e:
        logger.warning(f"Vector store check failed (will initialise on first request): {e}")
    yield
    logger.info("Healthcare AI Assistant shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Healthcare AI Assistant",
    description="RAG-powered healthcare assistant using Gemini + ChromaDB",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────
class IngestRequest(BaseModel):
    data_dir: Optional[str] = Field(default=None, description="Path to document folder (defaults to ./data)")


class IngestResponse(BaseModel):
    status: str
    documents_ingested: int
    chunks_stored: int
    filenames: list[str]
    message: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="Healthcare question to answer")


class SourceItem(BaseModel):
    document: str
    chunk: str
    relevance_score: Optional[float] = None


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    confidence: str
    intent: Optional[str] = None
    tool_used: Optional[str] = None


# ── Middleware: request timing ────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed = round((time.time() - start) * 1000, 1)
    logger.info(f"{request.method} {request.url.path} — {response.status_code} ({elapsed}ms)")
    return response


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
async def health_check():
    """Check service health and vector store status."""
    try:
        count = collection_count()
        return {
            "status": "healthy",
            "service": "Healthcare AI Assistant",
            "vector_store_chunks": count,
            "ready": count > 0,
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "detail": str(e)},
        )


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest(request: IngestRequest):
    """
    Ingest documents from the data directory into the vector store.
    Reads .txt and .md files, chunks them, embeds them, and stores in ChromaDB.
    """
    data_dir = request.data_dir or DATA_DIR
    logger.info(f"Ingestion requested from directory: {data_dir}")

    try:
        result = ingest_documents(data_dir)
        return IngestResponse(
            status="success",
            documents_ingested=result["documents_ingested"],
            chunks_stored=result["chunks_stored"],
            filenames=result["filenames"],
            message=f"Successfully ingested {result['documents_ingested']} documents into {result['chunks_stored']} chunks.",
        )
    except FileNotFoundError as e:
        logger.error(f"Ingestion failed — directory not found: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        logger.error(f"Ingestion failed — no documents: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Ingestion failed with unexpected error: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/ask", response_model=AskResponse, tags=["Q&A"])
async def ask(request: AskRequest):
    """
    Answer a healthcare question using RAG or the appointment booking tool.
    Returns an answer grounded in the indexed documents with source citations.
    """
    logger.info(f"Question received: '{request.question[:100]}'")

    try:
        result = handle_question(request.question)

        sources = [
            SourceItem(
                document=s["document"],
                chunk=s["chunk"],
                relevance_score=s.get("relevance_score"),
            )
            for s in result.get("sources", [])
        ]

        return AskResponse(
            answer=result["answer"],
            sources=sources,
            confidence=result.get("confidence", "low"),
            intent=result.get("intent"),
            tool_used=result.get("tool_used"),
        )

    except RuntimeError as e:
        logger.error(f"LLM error: {e}")
        raise HTTPException(status_code=502, detail=f"LLM error: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error in /ask: {e}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
