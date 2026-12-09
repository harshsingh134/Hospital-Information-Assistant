# Hospital Information Assistant

A bilingual (English & Hindi) RAG-powered **Hospital Information Assistant** built with **FastAPI**, **Streamlit**, **LangChain**, **ChromaDB**, **SQLite**, and the **Google Gemini API**.

## Live Demo

- **Frontend Application:** https://hospital-info-assistant.onrender.com
- **Backend API:** https://hospital-info-assistant-api.onrender.com
- **API Documentation:** https://hospital-info-assistant-api.onrender.com/docs
- **Backend Health Check:** https://hospital-info-assistant-api.onrender.com/health

> Note: The backend is hosted on Render's free instance and may take a little time to wake up after inactivity.

## Project Structure

```text
hospital-info-assistant/
├── .env.example                 # Environment variable template
├── README.md                    # Setup and usage instructions
├── requirements.txt             # Lightweight Python dependencies
├── data/
│   ├── hospital_info.txt        # General hospital, visiting, pharmacy, and lab info
│   ├── departments.json         # Department directory and bed availability
│   ├── doctors.json             # Doctor specializations, schedules, and statuses
│   └── backend/
│       ├── database.py          # SQLite persistence for chat history & appointments
│       └── main.py              # FastAPI REST API server
├── frontend/
│   └── app.py                   # Streamlit chat, directory, and booking UI
├── prompts/
│   └── system_prompt.txt        # Grounded, safety-aware assistant instructions
└── rag/
    ├── document_loader.py       # Loads TXT & JSON data into LangChain Documents
    ├── embeddings.py            # Gemini embedding model setup
    └── retriever.py             # ChromaDB indexing and similarity retrieval
```

## Key Features

- **Grounded RAG Q&A**: Answers questions about hospital facilities, doctors, departments, floor locations, bed availability, visiting hours, pharmacy/lab timings, and emergency contacts strictly from the `data/` files.
- **English & Hindi Support**: Understands queries in English, Hindi (Devanagari), and Hinglish, and replies in the patient's language.
- **Medical Safety Guardrails**: Never diagnoses conditions, prescribes medications, or replaces professional medical advice; directs urgent symptoms to Emergency Services.
- **Conversation Continuity**: Persists recent conversation turns per session in SQLite for natural follow-up questions.
- **Live Directory & Appointment Booking**: Browse departments/doctors and confirm outpatient bookings stored in SQLite (`APT-XXXXXX` confirmation codes).

## Setup Instructions

### 1. Prerequisites
- Python **3.11+**
- A Google Gemini API key from Google AI Studio

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and add your API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

## Running the Application

Run the FastAPI backend and Streamlit frontend in two separate terminals (from the project root folder):

**Terminal 1 — Start FastAPI Backend:**
```bash
uvicorn data.backend.main:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive API docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — Start Streamlit Frontend:**
```bash
streamlit run frontend/app.py
```
- Web UI opens at: `http://localhost:8501`

## API Endpoints

- `GET /health` — Backend health check
- `GET /departments` — List all hospital departments and bed counts
- `GET /doctors?department=...` — List doctors (optional department filter)
- `POST /chat` — Send a user message and receive a RAG-grounded response
- `GET /chat/{session_id}/history` — View saved session chat history
- `DELETE /chat/{session_id}/history` — Clear saved session chat history
- `POST /appointments` — Validate doctor availability and confirm an appointment in SQLite
- `GET /appointments` — List confirmed appointments
- `POST /rag/rebuild` — Rebuild the ChromaDB index after updating files in `data/`
