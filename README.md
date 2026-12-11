# AirGap AI

A **privacy-first, self-hosted open-weight AI chat platform**
powered by [Ollama](https://ollama.com/). Built for air-gapped, offline, and
on-premise environments where confidential work, proprietary code, internal
documents, model inference, and conversation history must stay strictly inside
your infrastructure with zero external data egress. Portable across laptops,
workstations, and private servers—backed by a modular FastAPI service, async
SQLite persistence, Server-Sent Events (SSE) streaming, and a React + TypeScript
UI.

## Architecture

```mermaid
flowchart LR
    UI["React + TypeScript UI<br/>(Vite)"] -- "REST + SSE (/api, /health)" --> API["FastAPI Backend<br/>(Routers + Pydantic v2)"]
    API -- "Async ORM + Migrations" --> DB[("SQLite<br/>(SQLAlchemy + aiosqlite)")]
    API -- "NDJSON Stream (/api/chat, /api/tags)" --> Ollama["Local Ollama Runtime"]
```

## Features

- **Real-time SSE Streaming:** Token-by-token responses with cancellation support
  and partial-output persistence on abort or mid-stream disconnect.
- **Confidential Local RAG (`Data` Tab):** Upload individual files or entire
  folders (`PDF`, `DOCX`, `TXT`, `MD`, code, CSV/JSON) with 100% local chunking,
  optional Ollama embeddings + cosine/BM25 hybrid retrieval (automatic BM25
  fallback when no embedding model is installed), and persisted source citations.
- **Sandboxed Tool Calling (`Tools` Tab):** Bounded multi-step tool loop for
  tool-capable Ollama models with toggleable built-in local tools
  (`get_current_datetime`, `calculate`, `search_knowledge_base`,
  `get_workspace_stats`, `analyze_text_stats`) and streamed execution cards.
- **Local Inference Telemetry (`Telemetry` Tab):** On-device tracking of TTFT,
  throughput (`tok/s`), prompt/completion tokens, success rates, RAG/tool usage,
  per-model breakdowns, and recent inference runs—zero external telemetry.
- **Rich Markdown & Reasoning Persistence:** Safe Markdown rendering (headings,
  tables, lists, fenced code blocks with one-click copy) and collapsible
  `<think>` / reasoning blocks persisted alongside token/throughput stats.
- **Model & Inference Controls:** Dynamic Ollama model discovery (displaying
  parameter size and quantization), live connectivity polling, system prompt
  presets, and persisted sampling settings (`temperature`, `top_p`, `top_k`,
  `repeat_penalty`, `num_ctx`, `num_predict`).
- **Conversation Management & Export:** Tabbed left sidebar (`Chats`, `Data`,
  `Tools`, `Telemetry`) with search, inline rename, inline delete confirmation,
  clean auto-generated titles, response regeneration, and one-click Markdown
  export.
- **Confidential & Local-First by Design:** Built for confidential workloads
  with zero cloud API keys, zero third-party telemetry, environment-based
  configuration, GitHub Actions CI, and API/SSE tests with mocked Ollama
  streaming.

## Technology

| Layer | Technology |
| --- | --- |
| Frontend | React 19, TypeScript, Vite |
| Backend | FastAPI, Pydantic v2, HTTPX, Uvicorn |
| Model runtime | Ollama |
| Database | SQLite with SQLAlchemy async sessions and `aiosqlite` |
| Streaming | Server-Sent Events (SSE) |
| CI | GitHub Actions (`unittest`, ESLint, `tsc`, Vite build) |

## Repository layout

```text
airgap-ai/
├── .github/workflows/
│   └── ci.yml                     # Automated backend & frontend CI checks
├── backend/
│   ├── app/
│   │   ├── config.py              # Environment / .env settings
│   │   ├── database.py            # Async SQLite engine, FK pragmas, migrations
│   │   ├── main.py                # FastAPI app factory, lifespan, /health
│   │   ├── models.py              # Conversation, Message, Document, Chunk, Telemetry ORM models
│   │   ├── schemas.py             # Pydantic request/response schemas
│   │   ├── routers/
│   │   │   ├── chat.py            # /api/chat/stream, /api/chat/regenerate, /api/models, /api/tools
│   │   │   ├── conversations.py   # /api/conversations CRUD routes
│   │   │   ├── documents.py       # /api/documents local RAG ingestion & search routes
│   │   │   └── telemetry.py       # /api/telemetry summary & reset routes
│   │   └── services/
│   │       ├── ollama.py          # Shared Ollama HTTP chat & embedding client
│   │       ├── rag.py             # Document extraction, chunking, BM25 & hybrid retrieval
│   │       └── tools.py           # Sandboxed local tool registry & AST math evaluator
│   ├── tests/
│   │   └── test_api.py            # API and SSE streaming tests
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/chat.ts            # Typed API and SSE client
│   │   ├── components/            # Sidebar, SettingsDrawer, MessageBubble, MarkdownContent, Icons
│   │   ├── hooks/useChat.ts       # Chat, model, health, and conversation state hook
│   │   ├── App.tsx                # Application shell and Markdown export
│   │   ├── App.css
│   │   └── index.css              # Theme tokens and base styles
│   └── vite.config.ts             # /api and /health proxy configuration
├── LICENSE
├── Makefile
└── README.md
```

## Prerequisites

- Python 3.9 or newer
- Node.js 20 or newer
- npm
- [Ollama](https://ollama.com/)

## Quick start

### 1. Start Ollama

```bash
ollama serve
```

Pull the default model (or any model you want to select in the UI):

```bash
ollama pull qwen3.5:4b-mlx
```

### 2. Start the backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env   # Optional: customize OLLAMA_URL, DEFAULT_MODEL, etc.
cd ..
make dev-backend
```

Interactive API docs and health status:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Health check: http://127.0.0.1:8000/health

### 3. Start the frontend

In a second terminal:

```bash
cd frontend && npm install && cd ..
make dev-frontend
```

Open `http://localhost:5173`. Vite proxies `/api` and `/health` requests to
`http://127.0.0.1:8000`.

## Configuration

Backend configuration is loaded from environment variables and an optional
`backend/.env` file (see [`backend/.env.example`](backend/.env.example)):

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama base URL |
| `DEFAULT_MODEL` | `qwen3.5:4b-mlx` | Fallback model tag |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Optional Ollama embedding model for hybrid RAG |
| `DATABASE_URL` | `sqlite+aiosqlite:///.../backend/airgap_ai.db` | Async SQLAlchemy DB URL |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed CORS origins |
| `MAX_HISTORY_MESSAGES` | `50` | Max prior messages included per chat turn |
| `RAG_TOP_K` | `4` | Default number of chunks retrieved per RAG turn |
| `RAG_CHUNK_SIZE` | `900` | Character target per knowledge base chunk |
| `RAG_CHUNK_OVERLAP` | `150` | Character overlap between adjacent chunks |
| `MAX_TOOL_ITERATIONS` | `4` | Max tool-calling rounds per assistant turn |

## API overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/conversations` | Create a conversation |
| `GET` | `/api/conversations` | List conversations |
| `GET` | `/api/conversations/{id}` | Load a conversation and its messages |
| `PATCH` | `/api/conversations/{id}` | Rename a conversation |
| `DELETE` | `/api/conversations/{id}` | Delete a conversation and its messages |
| `POST` | `/api/chat/stream` | Stream a chat response with RAG, tools, and telemetry SSE |
| `POST` | `/api/chat/regenerate` | Replace the last assistant reply and re-stream |
| `GET` | `/api/models` | List installed Ollama models and metadata |
| `GET` | `/api/tools` | List available local sandboxed tools |
| `GET` | `/api/documents` | List indexed local knowledge base documents |
| `POST` | `/api/documents/upload` | Ingest files/folders into local RAG chunks |
| `POST` | `/api/documents/search` | Query local RAG chunks directly |
| `DELETE` | `/api/documents/{id}` | Delete a document (`DELETE /api/documents` clears all) |
| `GET` | `/api/telemetry/summary` | Get local inference latency, token, and capability metrics |
| `DELETE` | `/api/telemetry` | Clear locally stored telemetry events |
| `GET` | `/health` | Check database and Ollama connectivity |

## Verification

Run the full check suite (backend unit/API tests, frontend ESLint, TypeScript
typecheck, and Vite production build):

```bash
make check
```

## Roadmap

- **Optional `pypdf` / OCR Support:** Richer extraction for complex multi-column
  or scanned PDFs.
- **Conversation Branching & Prompt Library:** Reusable local prompt templates and
  branching message trees.
- **Containerized Deployment:** `docker-compose.yml` preset pairing AirGap AI
  with a private Ollama instance.

## License

Licensed under the [MIT License](LICENSE).
