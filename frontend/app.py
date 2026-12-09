"""Streamlit frontend for the Hospital Information Assistant."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import date
from typing import Any

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def _api_request(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 30,
) -> Any:
    """Send an HTTP JSON request to the FastAPI backend using Python stdlib."""
    url = f"{BACKEND_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)

    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        raw_error = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(raw_error).get("detail", raw_error)
        except json.JSONDecodeError:
            detail = raw_error
        raise RuntimeError(f"API error ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot connect to backend at {BACKEND_URL}. "
            "Make sure the FastAPI server is running."
        ) from exc


def _init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _send_chat_message(user_text: str) -> None:
    """Send a message to /chat and append both user and assistant turns."""
    st.session_state.messages.append({"role": "user", "content": user_text})
    try:
        result = _api_request(
            "POST",
            "/chat",
            payload={
                "session_id": st.session_state.session_id,
                "message": user_text,
            },
            timeout=60,
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.get("reply", ""),
                "sources": result.get("sources", []),
            }
        )
    except RuntimeError as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f"⚠️ {exc}",
                "sources": [],
            }
        )


def _render_sidebar() -> None:
    """Render sidebar controls, backend status, and quick sample prompts."""
    with st.sidebar:
        st.title("🏥 Sunrise Valley Medical Center")
        st.caption("Hospital Information Assistant (English & Hindi)")

        try:
            health = _api_request("GET", "/health", timeout=5)
            st.success(f"Backend: {health.get('status', 'ok').upper()}")
        except RuntimeError:
            st.error("Backend: Disconnected")
            st.code("uvicorn data.backend.main:app --reload", language="bash")

        st.divider()
        st.markdown("**🚨 24/7 Emergency Helpline**")
        st.info("+1 (555) 014-2911\n\nGround Floor, North Wing")

        st.divider()
        st.markdown("**Quick Questions**")
        sample_questions = [
            "What are the hospital visiting hours?",
            "Which doctors are available in Cardiology?",
            "कार्डियोलॉजी और इमरजेंसी विभाग किस फ्लोर पर हैं?",
            "फार्मेसी और लैब के खुलने का समय क्या है?",
        ]
        for idx, question in enumerate(sample_questions):
            if st.button(question, key=f"sample_q_{idx}", use_container_width=True):
                st.session_state.pending_prompt = question

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                try:
                    _api_request("DELETE", f"/chat/{st.session_state.session_id}/history")
                except RuntimeError:
                    pass
                st.session_state.messages = []
                st.rerun()
        with col2:
            if st.button("🔄 Reindex RAG", use_container_width=True):
                try:
                    _api_request("POST", "/rag/rebuild", timeout=60)
                    st.toast("Knowledge base rebuilt!")
                except RuntimeError as exc:
                    st.error(str(exc))


def _render_chat_tab() -> None:
    """Render the interactive chat assistant tab."""
    st.subheader("Ask About Doctors, Departments, Timings & Facilities")
    st.caption(
        "Note: This assistant provides hospital information only and does not offer medical diagnoses or prescriptions."
    )

    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown(
                "Hello! नमस्ते! I am your Hospital Information Assistant. "
                "Ask me in **English** or **Hindi** about our doctors, departments, "
                "visiting hours, pharmacy/lab timings, or appointment booking."
            )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            sources = msg.get("sources") or []
            if msg["role"] == "assistant" and sources:
                st.caption(f"Sources: {', '.join(sources)}")

    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        _send_chat_message(queued)
        st.rerun()

    user_input = st.chat_input("Type your question in English or Hindi...")
    if user_input and user_input.strip():
        _send_chat_message(user_input.strip())
        st.rerun()


def _render_directory_tab() -> None:
    """Render live departments and doctors directories from the backend."""
    st.subheader("Departments & Doctors Directory")
    try:
        departments = _api_request("GET", "/departments")
        doctors = _api_request("GET", "/doctors")
    except RuntimeError as exc:
        st.warning(str(exc))
        return

    st.markdown("### 🏢 Departments & Bed Availability")
    dept_rows = [
        {
            "ID": d["department_id"],
            "Department": d["department_name"],
            "Floor": d["floor_location"],
            "Available Beds": f"{d['available_beds']} / {d['total_beds']}",
            "Services": ", ".join(d.get("available_services", [])),
        }
        for d in departments
    ]
    st.dataframe(dept_rows, use_container_width=True, hide_index=True)

    st.markdown("### 🩺 Doctors Schedule")
    dept_options = ["All"] + [d["department_name"] for d in departments]
    selected_dept = st.selectbox("Filter by Department", dept_options)

    filtered_doctors = (
        doctors
        if selected_dept == "All"
        else [d for d in doctors if d.get("department") == selected_dept]
    )
    doc_rows = [
        {
            "ID": doc["doctor_id"],
            "Doctor": doc["doctor_name"],
            "Specialization": doc["specialization"],
            "Department": doc["department"],
            "Timings": doc["consultation_timings"],
            "Status": doc["availability_status"],
        }
        for doc in filtered_doctors
    ]
    st.dataframe(doc_rows, use_container_width=True, hide_index=True)


def _render_appointment_tab() -> None:
    """Render the appointment booking form and confirmed bookings list."""
    st.subheader("Book an Outpatient Appointment")
    try:
        departments = _api_request("GET", "/departments")
        doctors = _api_request("GET", "/doctors")
    except RuntimeError as exc:
        st.warning(str(exc))
        return

    dept_names = [d["department_name"] for d in departments]
    selected_dept = st.selectbox("Select Department", dept_names, key="appt_dept")

    dept_doctors = [d for d in doctors if d.get("department") == selected_dept]
    doctor_labels = {
        f"{d['doctor_name']} ({d['specialization']} — {d['availability_status']})": d
        for d in dept_doctors
    }

    with st.form("appointment_form", clear_on_submit=False):
        selected_label = st.selectbox("Select Doctor", list(doctor_labels.keys()))
        patient_name = st.text_input("Patient Full Name", placeholder="e.g., Aarav Sharma")
        patient_phone = st.text_input("Contact Number", placeholder="e.g., +1 555-019-1234")
        col1, col2 = st.columns(2)
        with col1:
            preferred_date = st.date_input("Preferred Date", min_value=date.today())
        with col2:
            preferred_time = st.text_input("Preferred Time", value="10:30 AM")
        reason = st.text_area("Reason for Visit (Optional)", max_chars=500)
        submitted = st.form_submit_button("Confirm Appointment", type="primary")

    if submitted:
        chosen_doc = doctor_labels[selected_label]
        if not patient_name.strip() or not patient_phone.strip():
            st.error("Please enter both the patient's name and contact number.")
        else:
            try:
                booking = _api_request(
                    "POST",
                    "/appointments",
                    payload={
                        "patient_name": patient_name.strip(),
                        "patient_phone": patient_phone.strip(),
                        "department": selected_dept,
                        "doctor_name": chosen_doc["doctor_name"],
                        "preferred_date": preferred_date.isoformat(),
                        "preferred_time": preferred_time.strip(),
                        "reason": reason.strip(),
                    },
                )
                st.success(
                    f"Appointment Confirmed! Booking Code: **{booking['booking_code']}** "
                    f"with **{booking['doctor_name']}** ({booking['department']}) on "
                    f"**{booking['preferred_date']}** at **{booking['preferred_time']}**."
                )
            except RuntimeError as exc:
                st.error(str(exc))

    st.divider()
    st.markdown("### 📋 Recent Confirmed Appointments")
    try:
        appointments = _api_request("GET", "/appointments")
        if appointments:
            st.dataframe(
                [
                    {
                        "Booking Code": a["booking_code"],
                        "Patient": a["patient_name"],
                        "Department": a["department"],
                        "Doctor": a["doctor_name"],
                        "Date": a["preferred_date"],
                        "Time": a["preferred_time"],
                        "Status": a["status"],
                    }
                    for a in appointments
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No appointments booked yet.")
    except RuntimeError as exc:
        st.warning(str(exc))


def main() -> None:
    """Configure page layout and render the Streamlit application."""
    st.set_page_config(
        page_title="Hospital Information Assistant",
        page_icon="🏥",
        layout="wide",
    )
    _init_session_state()
    _render_sidebar()

    tab_chat, tab_directory, tab_appointments = st.tabs(
        ["💬 Chat Assistant", "🏥 Departments & Doctors", "📅 Book Appointment"]
    )
    with tab_chat:
        _render_chat_tab()
    with tab_directory:
        _render_directory_tab()
    with tab_appointments:
        _render_appointment_tab()


if __name__ == "__main__":
    main()
