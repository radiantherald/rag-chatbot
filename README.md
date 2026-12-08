# BBPS Circular Compliance Chatbot (Context Engineering)

A multi-agent circular compliance chatbot built with **FastAPI**, **LangGraph**, **Context Engineering** (structured circular registry + full-context/budgeted document store instead of vector-only chunking), and a **React + Vite** frontend.

## Architecture

- **[api_server.py](api_server.py)**: FastAPI backend (`BBPS Circular Compliance API`) handling authentication, knowledge base (KB) management, file ingestion, SSE/streaming chat, and serving the built frontend (`frontend/dist`).
- **[bbps_agents.py](bbps_agents.py)**: LangGraph multi-agent workflow orchestrating query routing, circular lookup, context assembly, and response generation.
- **[context_engine.py](context_engine.py)**: Context engineering layer managing the structured document store and context character budget (`DEFAULT_CONTEXT_CHAR_BUDGET`).
- **[circular_registry.py](circular_registry.py)**: Extracts and tracks circular metadata (circular numbers, versions, dates, teams/entities, and document enrichment).
- **[ingestion_service.py](ingestion_service.py)**: Parses PDFs (PyMuPDF), DOCX, CSV/Excel files, runs optional vision/OCR extraction via Ollama/OpenRouter, and handles tabular analytics.
- **[auth.py](auth.py)**: PostgreSQL-backed user authentication (`psycopg2`) with HMAC-signed tokens in `api_server.py`.
- **[frontend/](frontend/)**: React 18 + Vite UI (`bbps-compliance-ui`).
- **[circular_documents/](circular_documents/)**: Sample BBPS circular PDFs.
- **[test_bbps_multi_agent.py](test_bbps_multi_agent.py)**: Unit and integration tests for the registry, context engine, and multi-agent graph.

## Prerequisites

- **Python** 3.10–3.12 (`.venv` / `uv` or `pip`)
- **Node.js** & `npm` (for `frontend/`)
- **Ollama** running locally (default `http://127.0.0.1:11434`) or an **OpenRouter** API key (`OPENROUTER_API_KEY`)
- **PostgreSQL** database for user authentication (configured via `DB_*` env vars)

## Configuration

Create a `.env` file in the project root as needed:

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Local Ollama server URL |
| `OPENROUTER_API_KEY` | `""` | Optional OpenRouter API key (used instead of Ollama when set) |
| `OPENROUTER_MODEL` | `google/gemma-3-27b-it` | OpenRouter model ID |
| `BBPS_ENABLE_THINKING` | `0` | Enable model thinking mode (`1` / `true`) |
| `BBPS_MAX_CONTEXT_CHARS` | `DEFAULT_CONTEXT_CHAR_BUDGET` | Context budget per query |
| `BBPS_AUTH_SECRET` | `bbps-local-context-secret` | Secret for signing auth tokens |
| `DB_HOST` | `localhost` | PostgreSQL host |
| `DB_USER` | `postgres` | PostgreSQL user |
| `DB_PASS` | `Cokkies` | PostgreSQL password |
| `DB_NAME` | `vision_rag_db` | PostgreSQL database name |

## Running Locally

### 1. Backend (FastAPI)

```powershell
# Using the existing virtual environment
.\.venv\Scripts\python.exe -m uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev      # Dev server on http://localhost:5173
# Or build static assets served directly by FastAPI on port 8000:
npm run build
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest test_bbps_multi_agent.py -q
```
