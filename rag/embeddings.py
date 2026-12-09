"""Gemini embedding model configuration for the RAG pipeline."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key from GEMINI_API_KEY or GOOGLE_API_KEY."""
    load_dotenv(override=True)
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    placeholders = {
        "your_gemini_api_key_here",
        "your_actual_api_key",
        "your_actual_gemini_api_key",
    }
    if not api_key or api_key in placeholders:
        raise RuntimeError(
            "Missing valid GEMINI_API_KEY (or GOOGLE_API_KEY). "
            "Please configure your API key in the .env file."
        )
    return api_key


@lru_cache(maxsize=1)
def get_embedding_function() -> GoogleGenerativeAIEmbeddings:
    """Create and cache the Google Gemini embeddings client."""
    model_name = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    return GoogleGenerativeAIEmbeddings(
        model=model_name or DEFAULT_EMBEDDING_MODEL,
        google_api_key=get_gemini_api_key(),
    )
