"""FastAPI backend for the Hospital Information Assistant."""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.backend.database import (
    clear_chat_history,
    create_appointment,
    get_chat_history,
    init_db,
    list_appointments,
    load_departments,
    load_doctors,
    save_chat_message,
)
from rag.embeddings import get_gemini_api_key
from rag.retriever import format_retrieved_context, get_vectorstore, retrieve_context

load_dotenv()

SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "system_prompt.txt"
DEFAULT_CHAT_MODEL = "gemini-2.5-flash"


def _load_system_prompt() -> str:
    """Read the system prompt from prompts/system_prompt.txt."""
    if not SYSTEM_PROMPT_PATH.exists():
        raise RuntimeError(f"System prompt file not found at {SYSTEM_PROMPT_PATH}")
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()


def _get_chat_model() -> ChatGoogleGenerativeAI:
    """Create the Gemini chat LLM client via LangChain."""
    model_name = os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip()
    return ChatGoogleGenerativeAI(
        model=model_name or DEFAULT_CHAT_MODEL,
        temperature=0.2,
        google_api_key=get_gemini_api_key(),
    )


def _extract_text_content(content: object) -> str:
    """Normalize LangChain AIMessage content (string or block list) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite storage on application startup."""
    init_db()
    yield


app = FastAPI(
    title="Hospital Information Assistant API",
    version="1.0.0",
    description="RAG-powered assistant API for hospital details, doctors, departments, and appointments.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=12)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    sources: list[str]


class AppointmentRequest(BaseModel):
    patient_name: str = Field(..., min_length=2, max_length=120)
    patient_phone: str = Field(..., min_length=7, max_length=30)
    department: str = Field(..., min_length=2, max_length=100)
    doctor_name: str = Field(..., min_length=2, max_length=120)
    preferred_date: str = Field(..., min_length=4, max_length=40)
    preferred_time: str = Field(..., min_length=3, max_length=40)
    reason: str = Field(default="", max_length=500)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok", "service": "Hospital Information Assistant"}


@app.get("/departments")
def get_departments() -> list[dict]:
    """Return all hospital departments from departments.json."""
    return load_departments()


@app.get("/doctors")
def get_doctors(department: str | None = Query(default=None)) -> list[dict]:
    """Return hospital doctors, optionally filtered by department."""
    return load_doctors(department=department)


@app.post("/rag/rebuild")
def rebuild_rag_index() -> dict[str, str]:
    """Rebuild the ChromaDB index from files in the data/ folder."""
    try:
        get_vectorstore(force_rebuild=True)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"status": "rebuilt", "message": "ChromaDB hospital index rebuilt successfully."}


@app.get("/chat/{session_id}/history")
def read_chat_history(session_id: str, limit: int = Query(default=20, ge=1, le=100)) -> list[dict]:
    """Retrieve saved conversation messages for a session."""
    return get_chat_history(session_id=session_id, limit=limit)


@app.delete("/chat/{session_id}/history")
def delete_chat_history(session_id: str) -> dict[str, str]:
    """Clear conversation history for a session."""
    clear_chat_history(session_id=session_id)
    return {"status": "cleared", "session_id": session_id}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a patient query using RAG retrieval, chat history, and Gemini."""
    try:
        system_prompt = _load_system_prompt()
        docs = retrieve_context(request.message, k=request.top_k)
        context_block = format_retrieved_context(docs)
        history = get_chat_history(session_id=request.session_id, limit=8)
        llm = _get_chat_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RAG initialization error: {exc}") from exc

    messages: list[BaseMessage] = [
        SystemMessage(
            content=(
                f"{system_prompt}\n\n"
                "=== RETRIEVED HOSPITAL CONTEXT ===\n"
                f"{context_block}\n"
                "=== END OF CONTEXT ==="
            )
        )
    ]

    for item in history:
        if item["role"] == "user":
            messages.append(HumanMessage(content=item["message"]))
        elif item["role"] == "assistant":
            messages.append(AIMessage(content=item["message"]))

    messages.append(HumanMessage(content=request.message))

    try:
        ai_response = llm.invoke(messages)
        reply_text = _extract_text_content(ai_response.content)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM generation error: {exc}") from exc

    save_chat_message(request.session_id, "user", request.message)
    save_chat_message(request.session_id, "assistant", reply_text)

    sources = sorted({str(doc.metadata.get("source", "unknown")) for doc in docs})
    return ChatResponse(session_id=request.session_id, reply=reply_text, sources=sources)


@app.post("/appointments", status_code=201)
def book_appointment(request: AppointmentRequest) -> dict:
    """Book and confirm a hospital appointment in SQLite."""
    try:
        return create_appointment(
            patient_name=request.patient_name,
            patient_phone=request.patient_phone,
            department=request.department,
            doctor_name=request.doctor_name,
            preferred_date=request.preferred_date,
            preferred_time=request.preferred_time,
            reason=request.reason,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/appointments")
def get_appointments(limit: int = Query(default=50, ge=1, le=200)) -> list[dict]:
    """List saved appointments from SQLite."""
    return list_appointments(limit=limit)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("BACKEND_HOST", "127.0.0.1")
    port = int(os.getenv("BACKEND_PORT", "8000"))
    uvicorn.run("data.backend.main:app", host=host, port=port, reload=True)
