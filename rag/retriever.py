"""ChromaDB vector store initialization and document retrieval helpers."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag.document_loader import PROJECT_ROOT, load_hospital_documents
from rag.embeddings import get_embedding_function

load_dotenv()

DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_db"
DEFAULT_COLLECTION_NAME = "hospital_info"

_vectorstore_cache: Chroma | None = None


def _resolve_chroma_dir() -> Path:
    """Resolve the ChromaDB persistence directory relative to the project root."""
    configured = os.getenv("CHROMA_PERSIST_DIR", "").strip()
    if not configured:
        return DEFAULT_CHROMA_DIR
    path = Path(configured)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_vectorstore(force_rebuild: bool = False) -> Chroma:
    """Return the initialized Chroma vector store, indexing hospital documents if empty."""
    global _vectorstore_cache

    if _vectorstore_cache is not None and not force_rebuild:
        return _vectorstore_cache

    persist_dir = _resolve_chroma_dir()
    persist_dir.mkdir(parents=True, exist_ok=True)
    collection_name = os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION_NAME).strip()
    embedding_fn = get_embedding_function()

    vectorstore = Chroma(
        collection_name=collection_name or DEFAULT_COLLECTION_NAME,
        embedding_function=embedding_fn,
        persist_directory=str(persist_dir),
    )

    if force_rebuild:
        existing_ids = vectorstore.get().get("ids", [])
        if existing_ids:
            vectorstore.delete(ids=existing_ids)

    existing_count = len(vectorstore.get().get("ids", []))
    if existing_count == 0:
        documents = load_hospital_documents()
        if documents:
            doc_ids = [f"doc-{idx}" for idx in range(len(documents))]
            vectorstore.add_documents(documents=documents, ids=doc_ids)

    _vectorstore_cache = vectorstore
    return vectorstore


def retrieve_context(query: str, k: int = 5) -> list[Document]:
    """Retrieve the top-k most relevant hospital documents for a user query."""
    vectorstore = get_vectorstore()
    return vectorstore.similarity_search(query, k=k)


def format_retrieved_context(documents: list[Document]) -> str:
    """Format retrieved Document objects into a readable context block for the LLM."""
    if not documents:
        return "No matching hospital records found."

    formatted_chunks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        formatted_chunks.append(f"[Record {idx} - Source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted_chunks)
