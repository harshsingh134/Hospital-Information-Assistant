"""Document loaders that convert hospital text and JSON records into LangChain Documents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def _chunk_text(text: str, max_chars: int = 900) -> list[str]:
    """Split plain text into paragraph-grouped chunks without exceeding max_chars."""
    sections = [section.strip() for section in text.split("\n\n") if section.strip()]
    chunks: list[str] = []
    current = ""

    for section in sections:
        if current and len(current) + len(section) + 2 > max_chars:
            chunks.append(current)
            current = section
        else:
            current = f"{current}\n\n{section}" if current else section

    if current:
        chunks.append(current)

    return chunks


def _read_json(path: Path) -> list[dict[str, Any]]:
    """Read a JSON array file from disk."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def load_hospital_info_documents(data_dir: Path = DEFAULT_DATA_DIR) -> list[Document]:
    """Load general hospital details from hospital_info.txt into Document chunks."""
    info_path = data_dir / "hospital_info.txt"
    if not info_path.exists():
        return []

    raw_text = info_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    chunks = _chunk_text(raw_text)
    return [
        Document(
            page_content=chunk,
            metadata={
                "source": "hospital_info.txt",
                "doc_type": "hospital_info",
                "chunk_index": idx,
            },
        )
        for idx, chunk in enumerate(chunks)
    ]


def load_department_documents(data_dir: Path = DEFAULT_DATA_DIR) -> list[Document]:
    """Load department JSON records and a directory overview into Document objects."""
    dept_path = data_dir / "departments.json"
    if not dept_path.exists():
        return []

    departments = _read_json(dept_path)
    documents: list[Document] = []
    overview_lines: list[str] = ["Hospital Departments Directory:"]

    for dept in departments:
        services = ", ".join(dept.get("available_services", []))
        content = (
            f"Department ID: {dept.get('department_id', 'N/A')}\n"
            f"Department Name: {dept.get('department_name', 'N/A')}\n"
            f"Floor Location: {dept.get('floor_location', 'N/A')}\n"
            f"Available Services: {services}\n"
            f"Bed Availability: {dept.get('available_beds', 0)} available out of "
            f"{dept.get('total_beds', 0)} total beds"
        )
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": "departments.json",
                    "doc_type": "department",
                    "department_id": str(dept.get("department_id", "")),
                    "department_name": str(dept.get("department_name", "")),
                },
            )
        )
        overview_lines.append(
            f"- {dept.get('department_name', 'N/A')} ({dept.get('floor_location', 'N/A')}): "
            f"{dept.get('available_beds', 0)}/{dept.get('total_beds', 0)} beds available"
        )

    if len(overview_lines) > 1:
        documents.append(
            Document(
                page_content="\n".join(overview_lines),
                metadata={
                    "source": "departments.json",
                    "doc_type": "department_overview",
                },
            )
        )

    return documents


def load_doctor_documents(data_dir: Path = DEFAULT_DATA_DIR) -> list[Document]:
    """Load doctor JSON records and a doctor directory overview into Document objects."""
    doctors_path = data_dir / "doctors.json"
    if not doctors_path.exists():
        return []

    doctors = _read_json(doctors_path)
    documents: list[Document] = []
    overview_lines: list[str] = ["Hospital Doctors Directory:"]

    for doc in doctors:
        content = (
            f"Doctor ID: {doc.get('doctor_id', 'N/A')}\n"
            f"Doctor Name: {doc.get('doctor_name', 'N/A')}\n"
            f"Specialization: {doc.get('specialization', 'N/A')}\n"
            f"Department: {doc.get('department', 'N/A')}\n"
            f"Consultation Timings: {doc.get('consultation_timings', 'N/A')}\n"
            f"Availability Status: {doc.get('availability_status', 'N/A')}"
        )
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": "doctors.json",
                    "doc_type": "doctor",
                    "doctor_id": str(doc.get("doctor_id", "")),
                    "doctor_name": str(doc.get("doctor_name", "")),
                    "department": str(doc.get("department", "")),
                },
            )
        )
        overview_lines.append(
            f"- {doc.get('doctor_name', 'N/A')} | {doc.get('specialization', 'N/A')} "
            f"| {doc.get('department', 'N/A')} | {doc.get('consultation_timings', 'N/A')} "
            f"| Status: {doc.get('availability_status', 'N/A')}"
        )

    if len(overview_lines) > 1:
        documents.append(
            Document(
                page_content="\n".join(overview_lines),
                metadata={
                    "source": "doctors.json",
                    "doc_type": "doctor_overview",
                },
            )
        )

    return documents


def load_hospital_documents(data_dir: Path | None = None) -> list[Document]:
    """Load and combine all hospital info, department, and doctor documents."""
    target_dir = data_dir or DEFAULT_DATA_DIR
    return [
        *load_hospital_info_documents(target_dir),
        *load_department_documents(target_dir),
        *load_doctor_documents(target_dir),
    ]
