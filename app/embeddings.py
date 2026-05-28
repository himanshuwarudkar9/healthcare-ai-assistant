"""
embeddings.py
Handles document ingestion: reading → chunking → embedding → ChromaDB storage.
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import (
    EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION,
    DATA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

logger = logging.getLogger(__name__)

# ── Singletons ────────────────────────────────────────────────────────────────
# ── Singletons ────────────────────────────────────────────────────────────────
_embedding_model: SentenceTransformer | None = None
_chroma_client = None  # <-- Remove the type hint here to prevent the factory function crash
_collection = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully")
    return _embedding_model


def get_chroma_collection():
    global _chroma_client, _collection
    if _collection is None:
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = _chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB collection '{CHROMA_COLLECTION}' ready — {_collection.count()} docs stored")
    return _collection


# ── Core functions ─────────────────────────────────────────────────────────────

def read_documents(data_dir: str = DATA_DIR) -> List[Dict[str, str]]:
    """Read all .txt and .md files from the data directory."""
    docs = []
    data_path = Path(data_dir)
    if not data_path.exists():
        logger.error(f"Data directory not found: {data_dir}")
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for file_path in sorted(data_path.glob("**/*.txt")) :
        try:
            content = file_path.read_text(encoding="utf-8")
            docs.append({"filename": file_path.name, "content": content, "path": str(file_path)})
            logger.info(f"Read document: {file_path.name} ({len(content)} chars)")
        except Exception as e:
            logger.warning(f"Failed to read {file_path.name}: {e}")

    for file_path in sorted(data_path.glob("**/*.md")):
        try:
            content = file_path.read_text(encoding="utf-8")
            docs.append({"filename": file_path.name, "content": content, "path": str(file_path)})
            logger.info(f"Read document: {file_path.name} ({len(content)} chars)")
        except Exception as e:
            logger.warning(f"Failed to read {file_path.name}: {e}")

    logger.info(f"Total documents read: {len(docs)}")
    return docs


def chunk_documents(docs: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for doc in docs:
        parts = splitter.split_text(doc["content"])
        for idx, part in enumerate(parts):
            chunks.append({
                "id": f"{doc['filename']}::chunk_{idx}",
                "text": part.strip(),
                "filename": doc["filename"],
                "chunk_index": idx,
            })
    logger.info(f"Total chunks created: {len(chunks)}")
    return chunks


def embed_and_store(chunks: List[Dict[str, Any]]) -> int:
    """Generate embeddings and store in ChromaDB. Returns number of chunks stored."""
    model = get_embedding_model()
    collection = get_chroma_collection()

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [{"filename": c["filename"], "chunk_index": c["chunk_index"]} for c in chunks]

    logger.info(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    # Upsert in batches of 100 to stay within ChromaDB limits
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        collection.upsert(
            ids=ids[i:i+batch_size],
            documents=texts[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
        )

    logger.info(f"Stored {len(chunks)} chunks in ChromaDB")
    return len(chunks)


def ingest_documents(data_dir: str = DATA_DIR) -> Dict[str, Any]:
    """Full ingestion pipeline: read → chunk → embed → store."""
    logger.info(f"Starting ingestion from: {data_dir}")
    docs = read_documents(data_dir)
    if not docs:
        raise ValueError(f"No documents found in {data_dir}")
    chunks = chunk_documents(docs)
    stored = embed_and_store(chunks)
    return {
        "documents_ingested": len(docs),
        "chunks_stored": stored,
        "filenames": [d["filename"] for d in docs],
    }


def similarity_search(query: str, k: int = 3) -> List[Dict[str, Any]]:
    """Return top-k most relevant chunks for the given query."""
    model = get_embedding_model()
    collection = get_chroma_collection()

    query_embedding = model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    if results and results["documents"]:
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({
                "text": doc,
                "filename": meta.get("filename", "unknown"),
                "chunk_index": meta.get("chunk_index", 0),
                "distance": round(dist, 4),
            })
    logger.debug(f"Similarity search for '{query[:60]}...' returned {len(hits)} results")
    return hits


def collection_count() -> int:
    return get_chroma_collection().count()
