# Agentic RAG — Enterprise IT Support Copilot

[![Python Version](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.142.2-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1.10-FF4F00.svg)](https://langchain-ai.github.io/langgraph/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65.0-FF4B4B.svg?logo=streamlit)](https://streamlit.io/)
[![Pinecone](https://img.shields.io/badge/Pinecone-Vector%20DB-000000.svg)](https://www.pinecone.io/)
[![Groq](https://img.shields.io/badge/Groq-LPU%20Inference-f55036.svg)](https://groq.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

An intelligent, production-grade **Agentic Retrieval-Augmented Generation (RAG)** copilot engineered for enterprise IT support. Built with **LangGraph**, **FastAPI**, **Groq**, **Pinecone**, **Jina AI**, and **Streamlit**, this application orchestrates dynamic query routing, multi-tier evidence grading, automated web search fallback, query self-correction, conversation memory, and complete audit observability.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
  - [Workflow State Machine Diagram](#workflow-state-machine-diagram)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Environment Variables](#environment-variables)
- [Ingesting Knowledge Base Data](#ingesting-knowledge-base-data)
- [Running the Application](#running-the-application)
  - [1. Start FastAPI Backend](#1-start-fastapi-backend)
  - [2. Start Streamlit Frontend](#2-start-streamlit-frontend)
- [API Documentation](#api-documentation)
  - [`GET /api/health`](#get-apihealth)
  - [`POST /api/chat`](#post-apichat)
  - [`POST /api/chat/stream`](#post-apichatstream)
  - [`GET /api/kb/status`](#get-apikbstatus)
  - [`POST /api/ingestion`](#post-apiingestion)
- [Storage & Database Design](#storage--database-design)
- [Agentic Workflow & Execution Flow](#agentic-workflow--execution-flow)
- [Security & Error Handling](#security--error-handling)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)
- [Authors & Acknowledgments](#authors--acknowledgments)

---

## Overview

Traditional RAG systems execute static retrieve-then-read pipelines that fail when:
1. Queries are conversational greetings and do not require knowledge retrieval.
2. Internal documentation is missing, outdated, or insufficient, leading to silent hallucinations.
3. User prompts are phrased vaguely or lack key technical terminology.

**Agentic RAG** resolves these limitations through a cyclical **LangGraph state machine**:
- **Smart Query Routing**: Distinguishes between internal IT policy queries and general pleasantries.
- **Evidence Grading**: Formally evaluates retrieved internal chunks for relevance and completeness.
- **External Web Fallback**: Seamlessly falls back to Tavily Web Search when internal runbooks cannot resolve the issue.
- **Iterative Self-Correction**: Automatically rewrites ambiguous queries with technical context up to configurable retry limits.
- **Auditability & Traceability**: Persists structured query traces to SQLite and offers real-time node-by-node execution diagnostics in both API responses and the Streamlit UI.

---

## Key Features

- **Intelligent Routing**: Employs Pydantic structured output (`RouteDecision`) via Groq LLMs to direct queries to vector retrieval (`kb`) or conversational answering (`direct`). Includes heuristic fallback.
- **Vector Search with Jina AI & Pinecone**:
  - Uses Jina AI embeddings (`jina-embeddings-v2-base-en`, 768 dimensions).
  - Serverless Pinecone index management with namespace isolation (`rag`) and automated dimension validation.
  - Chunk ID deduplication using SHA-256 hashes of document source and content.
- **Two-Tier Evidence Evaluation**:
  - **Internal KB Grader**: Checks if private IT runbooks provide sufficient evidence to answer safely.
  - **Web Evidence Grader**: Evaluates external search results before allowing generation.
- **Automated Web Fallback (Tavily AI)**: Fetches real-time vendor and software support documentation when internal records are missing or weak.
- **Adaptive Query Rewriting**: If evidence remains weak, the LLM expands and refines the query with technical keywords and retries retrieval up to `MAX_RETRIES`.
- **State Checkpointing**: Supports PostgreSQL persistence (`PostgresSaver`) for conversation continuity across sessions, with graceful in-memory fallback (`MemorySaver`).
- **Context-Aware Multi-Turn Conversations**: Incorporates sliding-window chat history into generation and query comprehension.
- **Streaming & Real-Time Token Generation**:
  - FastAPI Server-Sent Events (SSE) endpoint emitting real-time node lifecycle events, status summaries, and streamed token chunks (`stream_ask`).
  - Interactive Streamlit dashboard showing real-time execution steps, citations, token stream animations, and diagnostics.
- **Multi-Format Document Ingestion**: Ingests `.pdf`, `.docx`, `.md`, and `.txt` files with chunking and token overlap via `RecursiveCharacterTextSplitter`.
- **Audit Logging**: Logs every user query, routing outcome, source used, and execution trace to an SQLite audit log database (`query_audit` table).

---

## System Architecture

The solution separates concerns between backend processing, graph orchestration, vector search, external tools, and frontend presentation:

```
┌────────────────────────────────────────────────────────┐
│                   Streamlit UI                         │
│   (Chat Interface, Document Uploader, Live SSE Viewer)  │
└──────────────────────────┬─────────────────────────────┘
                           │ HTTP / Server-Sent Events (SSE)
                           ▼
┌────────────────────────────────────────────────────────┐
│                  FastAPI Service                       │
│    (/api/chat, /api/chat/stream, /api/kb/status, ...)  │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│             LangGraph Agentic StateGraph               │
│                                                        │
│  [START] ──► [route_question]                          │
│                     │                                  │
│         ┌───────────┴───────────┐                      │
│         ▼                       ▼                      │
│   [retrieve_kb]          [direct_answer] ──► [END]     │
│         │                                              │
│         ▼                                              │
│    [grade_kb] ─────────────► [generate_from_kb] ──► [END]
│         │ (weak)                                       │
│         ▼                                              │
│   [search_web]                                         │
│         │                                              │
│         ▼                                              │
│    [grade_web] ────────────► [generate_from_web] ─► [END]
│         │ (weak)                                       │
│    ┌────┴────────────────────────┐                     │
│    │ (retries < max)             │ (retries >= max)    │
│    ▼                             ▼                     │
│ [rewrite_query] ──► [retrieve_kb] [insufficient] ──► [END]
└──────────────┬──────────────────────────┬──────────────┘
               │                          │
               ▼                          ▼
┌──────────────────────────────┐ ┌───────────────────────┐
│     Pinecone & Jina AI       │ │    Tavily Search      │
│  (Vector Search & Embeddings)│ │  (External Web Data)  │
└──────────────────────────────┘ └───────────────────────┘
```

### Workflow State Machine Diagram

```mermaid
graph TD
    Start([START]) --> Route[route_question]
    
    Route -->|route = 'direct'| DirectAnswer[direct_answer]
    DirectAnswer --> EndNode([END])
    
    Route -->|route = 'kb'| RetrieveKB[retrieve_kb]
    RetrieveKB --> GradeKB[grade_kb]
    
    GradeKB -->|kb_grade = 'good'| GenerateKB[generate_from_kb]
    GenerateKB --> EndNode
    
    GradeKB -->|kb_grade = 'weak'| SearchWeb[search_web]
    SearchWeb --> GradeWeb[grade_web]
    
    GradeWeb -->|web_grade = 'good'| GenerateWeb[generate_from_web]
    GenerateWeb --> EndNode
    
    GradeWeb -->|web_grade = 'weak' & retries < MAX_RETRIES| Rewrite[rewrite_query]
    Rewrite --> RetrieveKB
    
    GradeWeb -->|web_grade = 'weak' & retries >= MAX_RETRIES| Insufficient[insufficient]
    Insufficient --> EndNode
```

---

## Tech Stack

| Category | Technology | Description |
| :--- | :--- | :--- |
| **Language & Runtime** | Python 3.13+ | Modern Python async runtime managed via `uv` / `pip` |
| **Agent Orchestration** | [LangGraph](https://github.com/langchain-ai/langgraph) (v1.1.10) | Stateful graph-based agent orchestration & cyclical control flow |
| **LLM Inference** | [Groq](https://groq.com/) via `langchain-groq` | High-throughput LPU inference (e.g. `openai/gpt-oss-120b`) |
| **Vector Store** | [Pinecone](https://www.pinecone.io/) (v7.3.0) | Cloud-native serverless vector database (Cosine metric, AWS us-east-1) |
| **Embeddings** | [Jina AI](https://jina.ai/) | `jina-embeddings-v2-base-en` (768-dimensional dense vectors) |
| **Web Search** | [Tavily AI](https://tavily.com/) | Agentic search API optimized for factual LLM retrieval |
| **Backend Framework** | [FastAPI](https://fastapi.tiangolo.com/) (v0.142.2) | ASGI REST API with Server-Sent Events (SSE) streaming & CORS |
| **ASGI Server** | [Uvicorn](https://www.uvicorn.org/) (v0.35.0) | High-performance asynchronous web server |
| **Frontend UI** | [Streamlit](https://streamlit.io/) (v1.65.0) | Interactive dashboard with real-time token streaming & diagnostics |
| **State Persistence** | PostgreSQL / `MemorySaver` | `PostgresSaver` checkpointing for multi-turn state with in-memory fallback |
| **Audit Database** | SQLite (`sqlite3`) | Local transactional audit database (`data/audit.db`) |
| **Document Loaders** | `pypdf`, `python-docx`, `langchain-community` | Text extraction from PDF, DOCX, Markdown, and TXT |

---

## Project Structure

```
Agentic-Rag/
├── app/
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py              # FastAPI endpoints (chat, stream, status, ingestion)
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py              # Pydantic BaseSettings & environment loader
│   │   └── logging.py             # Centralized logging configuration
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── state.py               # Pydantic schemas (AgentState, RouteDecision, EvidenceGrade)
│   │   ├── vectorstore.py         # Pinecone client, Jina embeddings, index lifecycle
│   │   └── workflow.py            # LangGraph workflow, nodes, routing logic, SSE streamer
│   ├── services/
│   │   ├── __init__.py
│   │   ├── autdit.py              # SQLite audit persistence (query_audit table)
│   │   └── ingestion.py           # Document loading (.pdf, .docx, .md, .txt) & chunking
│   ├── main.py                    # FastAPI application initialization & middleware
│   └── __init__.py
├── data/
│   ├── audit.db                   # SQLite database storing execution audit records
│   └── sample_kb/                 # Seed enterprise IT markdown documents
│       ├── company_it_handbook.md
│       └── service_desk_runbook.md
├── uploads/                       # User-uploaded documents for knowledge indexing
├── tests/                         # Pytest test suite directory
├── .env.example                   # Environment configuration template
├── create_projects.py             # Repository scaffolding script
├── ingest_sample_kb.py            # Batch ingestion script for sample documents
├── pyproject.toml                 # Project metadata & dependency definitions
├── run.py                         # Standalone runner for single-document ingestion
├── streamlit_app.py               # Streamlit frontend web dashboard
└── uv.lock                        # Deterministic dependency lockfile
```

---

## Prerequisites

Before setting up the project, ensure you have the following:

- **Python**: Version `3.13` or higher (verified with `.python-version`).
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`.
- **API Keys**:
  - **Groq API Key**: [Console Groq](https://console.groq.com/) (for ChatGroq LLM).
  - **Pinecone API Key**: [Pinecone Console](https://app.pinecone.io/) (for vector indexing).
  - **Jina AI API Key**: [Jina AI](https://jina.ai/embeddings/) (for 768-dim embeddings).
  - **Tavily API Key**: [Tavily](https://tavily.com/) (for web search fallback).
- **PostgreSQL Database (Optional)**: Connection string for persistent LangGraph thread checkpoints. If omitted, the system automatically falls back to `MemorySaver`.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/kartik7310/Agentic-Rag.git
cd Agentic-Rag
```

### 2. Configure Python Virtual Environment

Using **uv** (recommended):
```bash
# Create virtual environment
uv venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install dependencies from pyproject.toml
uv sync
```

Using standard **pip**:
```bash
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -e .
```

### 3. Configure Environment Variables

Copy the example `.env.example` file to `.env`:

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```dotenv
# LLM Configuration (Groq)
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b

# Web Search Fallback (Tavily)
TAVILY_API_KEY=tvly-your_tavily_api_key_here

# Vector Database (Pinecone)
PINECONE_DB_KEY=pcsk_your_pinecone_api_key_here
PINECONE_INDEX_NAME=agentic-rag
PINECONE_NAMESPACE=rag

# Embeddings (Jina AI)
JINA_API_KEY=jina_your_jina_api_key_here
EMBEDDING_MODEL=jina-embeddings-v2-base-en

# RAG & Agent Settings
TOP_K=4
MAX_RETRIES=1
ADMIN_API_KEY=change-me

# Optional: PostgreSQL for Thread Checkpointing
# DB_URL=postgresql://user:password@localhost:5432/rag_checkpoint

# Storage & Backend Configuration
AUDIT_DB_PATH=data/audit.db
UPLOAD_DIR=uploads
SAMPLE_KB_DIR=data/sample_kb
BACKEND_URL=http://127.0.0.1:8000
```

---

## Environment Variables

| Variable | Type | Default | Required | Description |
| :--- | :--- | :--- | :---: | :--- |
| `GROQ_API_KEY` | String | *None* | **Yes** | API key for Groq LLM inference. |
| `GROQ_MODEL` | String | `openai/gpt-oss-120b` | **Yes** | Groq-hosted model identifier. |
| `PINECONE_DB_KEY` | String | *None* | **Yes** | Pinecone API key for vector storage operations. |
| `PINECONE_INDEX_NAME` | String | `agentic-rag` | **Yes** | Pinecone index name (created automatically if not present). |
| `PINECONE_NAMESPACE` | String | `rag` | No | Namespace partition within Pinecone. |
| `JINA_API_KEY` | String | *None* | **Yes** | Jina AI API key for generating text embeddings. |
| `EMBEDDING_MODEL` | String | `jina-embeddings-v2-base-en` | No | Embedding model name (dimension: 768). |
| `TAVILY_API_KEY` | String | *None* | **Yes** | Tavily search key used when internal KB evidence is weak. |
| `DB_URL` | String | `""` | No | PostgreSQL connection URI for LangGraph checkpoints. Falls back to memory if empty. |
| `TOP_K` | Integer | `4` | No | Number of chunks retrieved per vector search query. |
| `MAX_RETRIES` | Integer | `1` | No | Maximum number of query rewrite and re-retrieval cycles. |
| `ADMIN_API_KEY` | String | `change-me` | No | Authentication header value required for document ingestion when customized. |
| `AUDIT_DB_PATH` | Path | `data/audit.db` | No | Path to SQLite database storing query audit records. |
| `UPLOAD_DIR` | Path | `uploads` | No | Directory for storing uploaded documents. |
| `SAMPLE_KB_DIR` | Path | `data/sample_kb` | No | Directory holding default IT support documents. |
| `BACKEND_URL` | String | `http://127.0.0.1:8000` | No | FastAPI backend URL used by the Streamlit frontend. |

---

## Ingesting Knowledge Base Data

The repository includes enterprise sample knowledge base documents in `data/sample_kb/`:
- `company_it_handbook.md`: IT equipment, VPN, password requirements, software policies.
- `service_desk_runbook.md`: Common error codes, escalation paths, and incident response.

To index the sample documents into Pinecone:

```bash
python ingest_sample_kb.py
```

Expected output:
```text
Successfully added 6 chunks to vectorstore
```

Alternatively, to ingest an individual document via the standalone script:

```bash
python run.py
```

---

## Running the Application

For a complete setup, run both the **FastAPI backend** and the **Streamlit frontend**.

### 1. Start FastAPI Backend

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The server will initialize at `http://127.0.0.1:8000`.
- Interactive Swagger API docs: `http://127.0.0.1:8000/docs`
- Redoc documentation: `http://127.0.0.1:8000/redoc`

### 2. Start Streamlit Frontend

In a separate terminal window:

```bash
streamlit run streamlit_app.py --server.port 8501
```

Access the Streamlit web interface at `http://localhost:8501`.

> **Note:** The Streamlit app includes a direct in-process fallback. If the FastAPI backend is not running, Streamlit will invoke the LangGraph agent workflow locally without interruption.

---

## API Documentation

### `GET /api/health`

Verifies backend service operational health.

**Request:**
```http
GET /api/health HTTP/1.1
Host: 127.0.0.1:8000
```

**Response (200 OK):**
```json
{
  "status": "ok",
  "service": "Agentic IT Support Bot"
}
```

---

### `POST /api/chat`

Executes the synchronous agent workflow and returns the final answer with diagnostics and citations.

**Request:**
```http
POST /api/chat HTTP/1.1
Host: 127.0.0.1:8000
Content-Type: application/json

{
  "question": "How do I configure my company VPN on macOS?",
  "thread_id": "session_user_42",
  "chat_history": []
}
```

**Response (200 OK):**
```json
{
  "answer": "To configure your company VPN on macOS, install Cisco AnyConnect from the self-service portal, set the gateway to vpn.company.com, and authenticate using your corporate SSO credentials and MFA token.",
  "source_used": "private_kb",
  "citations": [
    {
      "title": "company_it_handbook.md",
      "url": "",
      "type": "private_kb"
    }
  ],
  "trace": [
    "Router → KB",
    "Retrieved 4 KB documents",
    "KB evidence grade → GOOD",
    "Answer generation → PRIVATE KB"
  ],
  "rewritten_query": "How do I configure my company VPN on macOS?",
  "chat_history": [
    {"role": "user", "content": "How do I configure my company VPN on macOS?"},
    {"role": "assistant", "content": "To configure your company VPN on macOS..."}
  ]
}
```

---

### `POST /api/chat/stream`

Streams node lifecycle updates, LLM token generations, and final completion formatted as Server-Sent Events (`text/event-stream`).

**Request:**
```http
POST /api/chat/stream HTTP/1.1
Host: 127.0.0.1:8000
Content-Type: application/json
Accept: text/event-stream

{
  "question": "What is error code 503 in our internal ticketing system?",
  "thread_id": "session_user_42",
  "chat_history": []
}
```

**SSE Events Streamed:**
```text
data: {"event": "node_update", "node": "route_question", "summary": "Query routed to Private Knowledge Base", "data": {...}}

data: {"event": "node_update", "node": "retrieve_kb", "summary": "Retrieved 4 documents from vector database", "data": {...}}

data: {"event": "token", "node": "generate_from_kb", "token": "According"}

data: {"event": "token", "node": "generate_from_kb", "token": " to"}

data: {"event": "done", "data": {"answer": "...", "source_used": "private_kb", "citations": [...], "trace": [...]}}
```

---

### `GET /api/kb/status`

Inspects vector database status, index metrics, and document lists.

**Request:**
```http
GET /api/kb/status HTTP/1.1
Host: 127.0.0.1:8000
```

**Response (200 OK):**
```json
{
  "status": "ready",
  "sample_documents": [
    "company_it_handbook.md",
    "service_desk_runbook.md"
  ],
  "uploaded_documents": [
    "network_guidelines.pdf"
  ],
  "supported_formats": [
    ".docx",
    ".md",
    ".pdf",
    ".txt"
  ],
  "vector_count": 18,
  "namespace": "rag",
  "index_name": "agentic-rag"
}
```

---

### `POST /api/ingestion`

Uploads and processes documents (`.pdf`, `.docx`, `.md`, `.txt`) into the Pinecone vector index.

**Request:**
```http
POST /api/ingestion HTTP/1.1
Host: 127.0.0.1:8000
x-admin-key: your-admin-key
Content-Type: multipart/form-data; boundary=boundary

--boundary
Content-Disposition: form-data; name="file"; filename="new_policy.pdf"
Content-Type: application/pdf

<binary PDF content>
--boundary--
```

**Response (200 OK):**
```json
{
  "message": "Document indexed successfully",
  "file": "new_policy.pdf",
  "chunks": 8,
  "ids_created": 8
}
```

---

## Storage & Database Design

### 1. SQLite Audit Database (`data/audit.db`)

Every executed query is audited in a local SQLite database for compliance and quality control:

```sql
CREATE TABLE IF NOT EXISTS query_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    source_used TEXT NOT NULL,
    trace_json TEXT NOT NULL
);
```

- **`created_at`**: UTC timestamp in ISO-8601 format.
- **`source_used`**: Provenance identifier (`private_kb`, `web_search`, `direct`, `insufficient_evidence`).
- **`trace_json`**: JSON-serialized list of strings detailing every step executed by LangGraph.

### 2. Pinecone Vector Storage

- **Index Metric**: Cosine similarity.
- **Dimension**: 768 dimensions (`jina-embeddings-v2-base-en`).
- **Namespace**: Controlled via `PINECONE_NAMESPACE` (default: `rag`).
- **Chunk ID Generation**: Deterministic SHA-256 hash formatted as:
  $$\text{id} = \text{SHA256}(\text{source} + \text{"\_"} + \text{page\_content})$$

### 3. Checkpointing (PostgreSQL / In-Memory)

- **PostgreSQL**: Configured with `DB_URL`. Managed by `langgraph.checkpoint.postgres.PostgresSaver` for resilient, production-ready thread persistence.
- **MemorySaver**: Fallback checkpointer automatically loaded if PostgreSQL is not configured or fails to connect.

---

## Agentic Workflow & Execution Flow

```
1. USER QUERY
   │
2. [route_question]
   ├── Direct chat / Greeting ────────► [direct_answer] ──► Final Output
   └── IT / Technical support inquiry ──► [retrieve_kb]
                                              │
3. [retrieve_kb] ◄──────────────────────┐     │ (Pinecone Vector Search)
   │                                    │     ▼
4. [grade_kb]                           │ 5. Sufficient evidence?
   ├── Yes (Good) ──────────────────────┼─────► [generate_from_kb] ──► Final Output
   └── No (Weak)                        │
          │                             │
          ▼                             │
6. [search_web] (Tavily AI Search)      │
          │                             │
7. [grade_web]                          │
   ├── Yes (Good) ──────────────────────┼─────► [generate_from_web] ──► Final Output
   └── No (Weak)                        │
          │                             │
8. Retries < MAX_RETRIES?               │
   ├── Yes ──► [rewrite_query] ─────────┘
   └── No  ──► [insufficient] ────────────────────────────────────────► Fallback Notice
```

1. **Routing**: `route_question` evaluates the input against a strict system prompt. Simple hellos or farewells bypass retrieval to reduce latency and cost.
2. **Retrieval**: `retrieve_kb` fetches `TOP_K` relevant chunks from the Pinecone vector index using Jina embeddings.
3. **Evidence Evaluation**: `grade_kb` checks whether retrieved context contains unambiguous answers.
4. **Web Search Fallback**: If internal documentation is missing or insufficient, `search_web` invokes Tavily search to fetch vendor or industry knowledge.
5. **Web Evaluation**: `grade_web` validates external web results.
6. **Query Rewriting**: If external results are also weak, `rewrite_query` optimizes the query with technical synonyms and redirects back to `retrieve_kb`.
7. **Synthesis & Grounding**: `generate_from_kb` and `generate_from_web` strictly bound the LLM to the provided context and format citations.

---

## Security & Error Handling

- **Admin Authorization**: The `/api/ingestion` endpoint protects against unauthorized document uploads via the `x-admin-key` header. If `ADMIN_API_KEY` is modified from the default `"change-me"`, any request lacking a matching key returns `HTTP 401 Unauthorized`.
- **File Type Whitelist**: Strict validation restricts uploads to `.pdf`, `.docx`, `.md`, and `.txt`. Unsupported extensions return `HTTP 400 Bad Request`.
- **Graceful Fault Tolerance**:
  - If structured output parsing fails on Groq, the router falls back to keyword-based heuristics.
  - If PostgreSQL checkpointer initialization fails, the engine falls back to in-memory checkpointing (`MemorySaver`) without crashing the application.
  - If the FastAPI server is unreachable, the Streamlit frontend switches dynamically to direct local execution.
- **Path Traversal Protection**: Upload paths are sanitized using `Path(file.filename).name` to eliminate directory traversal risks.
- **Audit Failure Isolation**: Audit database writes are wrapped in error-handling blocks to prevent storage write errors from breaking chat responses.

---

## Testing

Run tests using `pytest`:

```bash
pytest -v
```

---

## Troubleshooting

| Issue | Solution |
| :--- | :--- |
| **Missing API Keys (`RuntimeError`)** | Ensure `.env` contains valid `GROQ_API_KEY`, `PINECONE_DB_KEY`, `JINA_API_KEY`, and `TAVILY_API_KEY`. |
| **Unsupported Embedding Model** | Set `EMBEDDING_MODEL=jina-embeddings-v2-base-en` (768 dimensions) in `.env`. |
| **Pinecone Dimension Mismatch** | The app auto-recreates mismatched indexes, or delete the old index in your Pinecone dashboard. |
| **PostgresSaver Warning** | Non-fatal fallback to `MemorySaver`. Add a valid PostgreSQL URI in `DB_URL` if persistent threads are required. |
| **Streamlit: Direct LangGraph Mode** | Backend is offline. Start it with `uvicorn app.main:app --port 8000` or check `BACKEND_URL`. |


---

## Roadmap

- [x] LangGraph cyclical agent orchestration with conditional routing.
- [x] Dual-stage evidence grading (KB + Web).
- [x] Tavily web search fallback integration.
- [x] Multi-format document ingestion (`.pdf`, `.docx`, `.md`, `.txt`).
- [x] Pinecone serverless vector index with Jina embeddings.
- [x] FastAPI streaming SSE endpoint and Streamlit UI.
- [x] Multi-turn conversation memory with context tracking.
- [x] SQLite audit logging for queries and execution traces.
- [ ] Hybrid search (BM25 lexical + dense vector retrieval).
- [ ] User authentication and role-based access control (RBAC).
- [ ] Exportable audit reports and admin analytics dashboard.
- [ ] Containerization with Docker and Docker Compose.

---

## Contributing

Contributions are welcome! Please follow these steps:

1. **Fork the Repository**: Click the *Fork* button at the top right of GitHub.
2. **Create a Feature Branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Commit Your Changes**: Follow clear, conventional commit messages.
   ```bash
   git commit -m "feat: add hybrid bm25 retrieval support"
   ```
4. **Push to Your Branch**:
   ```bash
   git push origin feature/your-feature-name
   ```
5. **Open a Pull Request**: Submit your pull request to the `main` branch with a description of your changes.

---

## License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for full license terms and conditions.

---

## Authors & Acknowledgments

- **Author**: [Kartik Lathiyan](https://github.com/kartik7310) (`kartiklathiyan455@gmail.com`)
- **Repository**: [https://github.com/kartik7310/Agentic-Rag](https://github.com/kartik7310/Agentic-Rag)
- Built with [LangChain & LangGraph](https://github.com/langchain-ai), [FastAPI](https://fastapi.tiangolo.com/), [Groq](https://groq.com/), [Pinecone](https://www.pinecone.io/), [Jina AI](https://jina.ai/), and [Streamlit](https://streamlit.io/).
