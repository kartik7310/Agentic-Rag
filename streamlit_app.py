import os
import json
import uuid
import logging
from pathlib import Path
from typing import Generator, Dict, Any, List
import httpx
import streamlit as st

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Backend URL configuration (defaults to http://127.0.0.1:8000)
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "change-me")

# Page Configuration
st.set_page_config(
    page_title="Enterprise IT Support Copilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom minimal styling for source badges and citations
st.markdown(
    """
    <style>
    .source-badge-kb {
        display: inline-block;
        background-color: #e3f2fd;
        color: #0d47a1;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .source-badge-web {
        display: inline-block;
        background-color: #fff3e0;
        color: #e65100;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .citation-card {
        padding: 8px 12px;
        border-radius: 6px;
        background-color: rgba(120, 120, 120, 0.08);
        margin-bottom: 6px;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"


# ==============================================================================
# Cached Backend Communication (Zero Latency on Chat Input)
# ==============================================================================

def check_backend_alive() -> bool:
    """Check if the FastAPI backend is running and healthy."""
    try:
        response = httpx.get(f"{BACKEND_URL}/api/health", timeout=1.0)
        return response.status_code == 200
    except Exception:
        return False


@st.cache_data(ttl=20, show_spinner=False)
def check_cached_backend_alive() -> bool:
    return check_backend_alive()


def fetch_kb_status_live() -> Dict[str, Any]:
    """Fetch KB index status and document inventory from API or local engine."""
    try:
        response = httpx.get(f"{BACKEND_URL}/api/kb/status", timeout=2.5)
        if response.status_code == 200:
            return response.json()
    except Exception as exc:
        logger.debug(f"FastAPI not reachable for kb status: {exc}. Using local engine.")

    # Fallback to local service if backend server isn't running
    try:
        from app.core.config import get_settings
        from app.rag.vectorstore import ensure_index
        from app.services.ingestion import file_format

        settings = get_settings()
        sample_dir = Path(settings.SAMPLE_KB_DIR)
        upload_dir = Path(settings.UPLOAD_DIR)

        sample_docs = [p.name for p in sample_dir.iterdir() if p.is_file()] if sample_dir.exists() else []
        uploaded_docs = [p.name for p in upload_dir.iterdir() if p.is_file()] if upload_dir.exists() else []

        vector_count = None
        try:
            idx = ensure_index()
            stats = idx.describe_index_stats()
            ns = stats.get("namespaces", {}) if isinstance(stats, dict) else getattr(stats, "namespaces", {})
            target = ns.get(settings.PINECONE_NAMESPACE, {}) if isinstance(ns, dict) else {}
            vector_count = target.get("vector_count") if isinstance(target, dict) else getattr(target, "vector_count", None)
            if vector_count is None:
                vector_count = stats.get("total_vector_count") if isinstance(stats, dict) else getattr(stats, "total_vector_count", 0)
        except Exception:
            pass

        return {
            "status": "ready" if vector_count is not None else "degraded",
            "sample_documents": sorted(sample_docs),
            "uploaded_documents": sorted(uploaded_docs),
            "supported_formats": sorted(list(file_format)),
            "vector_count": vector_count,
            "namespace": settings.PINECONE_NAMESPACE,
            "index_name": settings.PINECONE_INDEX_NAME,
        }
    except Exception as local_err:
        return {
            "status": "error",
            "error": str(local_err),
            "sample_documents": [],
            "uploaded_documents": [],
            "supported_formats": [".docx", ".md", ".pdf", ".txt"],
            "vector_count": 0,
        }


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_kb_status() -> Dict[str, Any]:
    return fetch_kb_status_live()


def upload_and_ingest_document(file_name: str, file_bytes: bytes, admin_key: str = "") -> Dict[str, Any]:
    """Upload document to backend API or direct ingestion pipeline."""
    effective_key = admin_key or ADMIN_API_KEY
    try:
        files = {"file": (file_name, file_bytes)}
        headers = {"x-admin-key": effective_key} if effective_key else {}
        response = httpx.post(f"{BACKEND_URL}/api/ingestion", files=files, headers=headers, timeout=60.0)
        if response.status_code == 200:
            return response.json()
        elif response.status_code == 400:
            return {"error": response.json().get("detail", "Invalid file")}
        elif response.status_code == 401:
            return {"error": "Unauthorized: Invalid admin key"}
    except Exception as exc:
        logger.debug(f"FastAPI not reachable for ingestion: {exc}. Using local pipeline.")

    # Fallback to local ingestion
    try:
        from app.core.config import get_settings
        from app.services.ingestion import load_file, chunk_documents, file_format
        from app.rag.vectorstore import add_documents

        settings = get_settings()
        suffix = Path(file_name).suffix.lower()
        if suffix not in file_format:
            return {"error": f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(file_format))}"}

        upload_dir = Path(settings.UPLOAD_DIR)
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / Path(file_name).name
        dest.write_bytes(file_bytes)

        docs = load_file(dest)
        chunks = chunk_documents(docs)
        ids = add_documents(chunks)
        return {
            "message": "Document indexed successfully",
            "file": dest.name,
            "chunks": len(chunks),
            "ids_created": len(ids),
        }
    except Exception as local_err:
        return {"error": f"Failed to ingest document: {str(local_err)}"}


def stream_agent_execution(
    question: str,
    thread_id: str = "default_thread",
    chat_history: List[Dict[str, Any]] = None,
) -> Generator[Dict[str, Any], None, None]:
    """Stream LangGraph events via FastAPI SSE endpoint or local stream_ask engine."""
    payload = {
        "question": question,
        "thread_id": thread_id,
        "chat_history": chat_history or [],
    }
    connected_to_api = False
    try:
        with httpx.Client(timeout=90.0) as client:
            with client.stream("POST", f"{BACKEND_URL}/api/chat/stream", json=payload) as response:
                if response.status_code == 200:
                    connected_to_api = True
                    for line in response.iter_lines():
                        if line.startswith("data: "):
                            raw_data = line[6:].strip()
                            if raw_data:
                                try:
                                    yield json.loads(raw_data)
                                except json.JSONDecodeError:
                                    continue
                    return
    except Exception as exc:
        logger.debug(f"FastAPI streaming unreachable ({exc}). Falling back to local engine.")

    if not connected_to_api:
        from app.rag.workflow import stream_ask
        for event in stream_ask(question, thread_id=thread_id, chat_history=chat_history):
            yield event


# ==============================================================================
# Helper Formatting Functions
# ==============================================================================

def format_source_label(source_used: str) -> str:
    mapping = {
        "private_kb": "Private Knowledge Base",
        "web_search": "Web Search (External)",
        "web": "Web Search (External)",
        "direct": "Direct Response (No Retrieval)",
        "insufficient_evidence": "Insufficient Evidence",
    }
    return mapping.get(source_used, source_used or "Completed")


def render_citations_block(citations: List[Dict[str, Any]]):
    """Render citations cleanly with badges and links."""
    if not citations:
        return

    st.markdown("##### 📌 Sources & Citations")
    for idx, cite in enumerate(citations, 1):
        c_type = cite.get("type", "private_kb")
        title = cite.get("title", "Untitled Source")
        url = cite.get("url", "")
        meta = cite.get("metadata", {})

        meta_parts = []
        if isinstance(meta, dict):
            if meta.get("page") is not None:
                meta_parts.append(f"Page {meta['page']}")
            if meta.get("start_index") is not None:
                meta_parts.append(f"Offset {meta['start_index']}")

        meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""

        if c_type == "web" and url:
            st.markdown(
                f"<div class='citation-card'>"
                f"<span class='source-badge-web'>WEB</span> "
                f"<a href='{url}' target='_blank' style='text-decoration:none; font-weight:500;'>{title}</a>{meta_str}"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='citation-card'>"
                f"<span class='source-badge-kb'>KB</span> "
                f"<strong>{title}</strong>{meta_str}"
                f"</div>",
                unsafe_allow_html=True,
            )


def render_diagnostics_expander(msg_data: Dict[str, Any]):
    """Render execution diagnostics and audit trace."""
    source_used = msg_data.get("source_used", "N/A")
    current_query = msg_data.get("current_query", "N/A")
    retry_count = msg_data.get("retry_count", 0)
    trace = msg_data.get("trace", [])

    st.markdown(f"**Evidence Source Used:** `{format_source_label(source_used)}`")
    if current_query:
        st.markdown(f"**Processed Query:** `{current_query}`")
    st.markdown(f"**Query Retries:** `{retry_count}`")

    if trace:
        st.markdown("**LangGraph Execution Trace:**")
        for i, step in enumerate(trace, 1):
            st.markdown(f"{i}. `{step}`")


# ==============================================================================
# Sidebar: Ingestion & Knowledge Base Status
# ==============================================================================

with st.sidebar:
    st.title("⚙️ System Control")
    st.markdown("Enterprise IT Support Knowledge Base")

    # Refresh status button
    if st.button("🔄 Refresh Knowledge Base Status", use_container_width=True):
        get_cached_kb_status.clear()
        check_cached_backend_alive.clear()
        st.rerun()

    # Fast cached status lookup (no freeze on chat input)
    kb_info = get_cached_kb_status()
    vec_count = kb_info.get("vector_count")
    status_str = kb_info.get("status", "unknown")

    if status_str == "ready":
        st.success(f"● Index Ready: **{vec_count if vec_count is not None else 0}** vectors indexed")
    else:
        st.warning(f"● Index Status: {status_str}")

    st.divider()

    # Document Ingestion Section
    st.subheader("📄 Document Ingestion")
    st.caption("Supported formats: `.pdf`, `.docx`, `.md`, `.txt`")

    admin_key_input = st.text_input(
        "Admin Key (optional)",
        value=ADMIN_API_KEY if ADMIN_API_KEY != "change-me" else "",
        type="password",
        help="Only required if a custom ADMIN_API_KEY is configured in backend settings.",
    )

    uploaded_files = st.file_uploader(
        "Upload IT documents",
        type=["pdf", "docx", "md", "txt"],
        accept_multiple_files=True,
        help="Files are chunked, embedded with Jina AI, and indexed into Pinecone.",
    )

    if st.button("📥 Index Uploaded Files", use_container_width=True, disabled=not uploaded_files):
        if uploaded_files:
            progress_bar = st.progress(0)
            status_container = st.container()

            for i, uploaded_file in enumerate(uploaded_files):
                file_bytes = uploaded_file.read()
                file_name = uploaded_file.name

                with status_container:
                    with st.spinner(f"Indexing '{file_name}'..."):
                        result = upload_and_ingest_document(file_name, file_bytes, admin_key=admin_key_input)
                        if "error" in result:
                            st.error(f"❌ **{file_name}**: {result['error']}")
                        else:
                            st.success(
                                f"✅ **{file_name}**: {result.get('chunks', 0)} chunks indexed ({result.get('ids_created', 0)} vectors)"
                            )

                progress_bar.progress((i + 1) / len(uploaded_files))

            get_cached_kb_status.clear()
            st.rerun()

    # Indexed Documents List
    sample_docs = kb_info.get("sample_documents", [])
    user_docs = kb_info.get("uploaded_documents", [])

    with st.expander("📚 Indexed Documents Inventory", expanded=False):
        if sample_docs:
            st.markdown("**Sample IT Knowledge Base:**")
            for doc in sample_docs:
                st.markdown(f"- 📄 `{doc}`")

        if user_docs:
            st.markdown("**Uploaded User Documents:**")
            for doc in user_docs:
                st.markdown(f"- 📁 `{doc}`")

        if not sample_docs and not user_docs:
            st.caption("No documents indexed yet.")

    st.divider()

    # Clear Conversation
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
        st.rerun()

    # Backend Connection info
    api_online = check_cached_backend_alive()
    if api_online:
        st.caption(f"Backend API: 🟢 Connected ({BACKEND_URL})")
    else:
        st.caption("Backend API: ⚪ Direct LangGraph Mode")


# ==============================================================================
# Main Chat Area (Immediate ChatGPT-style Render)
# ==============================================================================

st.title("💬 IT Support Assistant")
st.caption("Agentic RAG with LangGraph Orchestration • Context Memory • Tavily Web Fallback")

# 1. Render all past conversation messages from session_state
for msg in st.session_state.messages:
    role = msg.get("role")
    content = msg.get("content", "")

    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)
    elif role == "assistant":
        with st.chat_message("assistant"):
            exec_steps = msg.get("execution_steps", [])
            source_used = msg.get("source_used", "")
            if exec_steps:
                with st.status(f"Completed ({format_source_label(source_used)})", state="complete", expanded=False):
                    for step in exec_steps:
                        st.write(step)

            st.markdown(content)

            citations = msg.get("citations", [])
            if citations:
                render_citations_block(citations)

            if msg.get("trace"):
                with st.expander("🔍 Execution Trace & Diagnostics", expanded=False):
                    render_diagnostics_expander(msg)

# 2. Capture new user input
user_prompt = st.chat_input("Ask an IT support question (e.g. 'How do I set up VPN?', 'Password reset policy')...")

if user_prompt:
    prompt_text = user_prompt.strip()

    # Prepare chat history for context memory before appending current prompt
    chat_history_for_agent = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m.get("content")
    ]

    # Immediately append and display user message on screen (0ms delay)
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"):
        st.markdown(prompt_text)

    # Open assistant container immediately for real-time streaming
    with st.chat_message("assistant"):
        status_box = st.status("Analyzing request...", expanded=True)
        execution_steps: List[str] = []

        answer_placeholder = st.empty()
        accumulated_tokens: List[str] = []

        final_data: Dict[str, Any] = {
            "answer": "",
            "source_used": "",
            "citations": [],
            "trace": [],
            "current_query": prompt_text,
            "retry_count": 0,
        }

        has_error = False
        error_message = ""

        try:
            for event in stream_agent_execution(
                question=prompt_text,
                thread_id=st.session_state.thread_id,
                chat_history=chat_history_for_agent,
            ):
                event_type = event.get("event")

                if event_type == "node_update":
                    node_name = event.get("node", "unknown")
                    summary = event.get("summary", f"Finished {node_name}")
                    node_data = event.get("data", {})

                    step_line = f"✓ **`{node_name}`**: {summary}"
                    execution_steps.append(step_line)

                    with status_box:
                        st.write(step_line)

                    status_box.update(label=f"Executing: {node_name}...", state="running")

                elif event_type == "token":
                    token = event.get("token", "")
                    if token:
                        accumulated_tokens.append(token)
                        answer_placeholder.markdown("".join(accumulated_tokens) + "▌")

                elif event_type == "done":
                    final_data = event.get("data", {})
                    answer_text = final_data.get("answer") or "".join(accumulated_tokens)
                    final_data["answer"] = answer_text

                    src_label = format_source_label(final_data.get("source_used", ""))
                    status_box.update(label=f"Completed ({src_label})", state="complete", expanded=False)

                    answer_placeholder.markdown(answer_text)

                elif event_type == "error":
                    has_error = True
                    error_message = event.get("error", "An error occurred during execution.")
                    status_box.update(label="Execution Failed", state="error", expanded=True)
                    with status_box:
                        st.error(f"Error: {error_message}")

        except Exception as exc:
            has_error = True
            error_message = str(exc)
            status_box.update(label="Execution Failed", state="error", expanded=True)
            with status_box:
                st.error(f"Execution Error: {error_message}")

        if has_error and not accumulated_tokens:
            fallback_answer = "⚠️ I encountered an error while processing your request. Please try again or contact IT support."
            answer_placeholder.markdown(fallback_answer)
            final_data["answer"] = fallback_answer

        citations = final_data.get("citations", [])
        if citations:
            render_citations_block(citations)

        if final_data.get("trace"):
            with st.expander("🔍 Execution Trace & Diagnostics", expanded=False):
                render_diagnostics_expander(final_data)

        st.session_state.messages.append({
            "role": "assistant",
            "content": final_data.get("answer", "".join(accumulated_tokens)),
            "source_used": final_data.get("source_used", ""),
            "citations": citations,
            "trace": final_data.get("trace", []),
            "current_query": final_data.get("current_query", prompt_text),
            "retry_count": final_data.get("retry_count", 0),
            "execution_steps": execution_steps,
        })
