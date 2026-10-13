import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.autdit import write_audit
from app.rag.workflow import ask, stream_ask
from app.rag.vectorstore import add_documents, ensure_index
from app.services.ingestion import load_file, chunk_documents, file_format

router = APIRouter(prefix="/api")
settings = get_settings()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=3000)
    thread_id: str = Field(default="default_thread")
    chat_history: list[dict] = Field(default_factory=list)


@router.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}


@router.post("/chat")
def chat(payload: ChatRequest):
    try:
        result = ask(
            question=payload.question,
            thread_id=payload.thread_id,
            chat_history=payload.chat_history,
        )

        write_audit(
            question=payload.question,
            source_used=result["source_used"],
            trace=result["trace"],
        )
        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "citations": result.get("citations"),
            "trace": result.get("trace", []),
            "rewritten_query": result.get("current_query", payload.question),
            "chat_history": result.get("chat_history", []),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/chat/stream")
def chat_stream(payload: ChatRequest):
    """
    Stream LangGraph execution events, real-time token chunks, and final completion.
    Formats as Server-Sent Events (SSE).
    """
    def event_generator():
        try:
            for item in stream_ask(
                question=payload.question,
                thread_id=payload.thread_id,
                chat_history=payload.chat_history,
            ):
                yield f"data: {json.dumps(item)}\n\n"
        except Exception as exc:
            err_payload = {"event": "error", "error": str(exc)}
            yield f"data: {json.dumps(err_payload)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/kb/status")
def kb_status():
    """
    Retrieve knowledge base indexing status, document lists, and Pinecone vector count.
    """
    try:
        sample_kb_dir = Path(settings.SAMPLE_KB_DIR)
        upload_dir = Path(settings.UPLOAD_DIR)

        sample_docs = [p.name for p in sample_kb_dir.iterdir() if p.is_file()] if sample_kb_dir.exists() else []
        uploaded_docs = [p.name for p in upload_dir.iterdir() if p.is_file()] if upload_dir.exists() else []

        # Vector stats
        vector_count = None
        index_ready = False
        try:
            index = ensure_index()
            stats = index.describe_index_stats()
            index_ready = True
            ns_stats = stats.get("namespaces", {}) if isinstance(stats, dict) else getattr(stats, "namespaces", {})
            target_ns = ns_stats.get(settings.PINECONE_NAMESPACE, {}) if isinstance(ns_stats, dict) else {}
            vector_count = target_ns.get("vector_count") if isinstance(target_ns, dict) else getattr(target_ns, "vector_count", None)
            if vector_count is None:
                vector_count = stats.get("total_vector_count") if isinstance(stats, dict) else getattr(stats, "total_vector_count", 0)
        except Exception:
            index_ready = False

        return {
            "status": "ready" if index_ready else "degraded",
            "sample_documents": sorted(sample_docs),
            "uploaded_documents": sorted(uploaded_docs),
            "supported_formats": sorted(list(file_format)),
            "vector_count": vector_count,
            "namespace": settings.PINECONE_NAMESPACE,
            "index_name": settings.PINECONE_INDEX_NAME,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/ingestion")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    if settings.ADMIN_API_KEY and settings.ADMIN_API_KEY != "change-me":
        if x_admin_key != settings.ADMIN_API_KEY:
            raise HTTPException(status_code=401, detail="Invalid admin key")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in file_format:
        raise HTTPException(status_code=400, detail=f"Supported file types: {', '.join(sorted(file_format))}")

    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())

    try:
        docs = load_file(dest)
        chunks = chunk_documents(docs)
        ids = add_documents(chunks)
        return {
            "message": "Document indexed successfully",
            "file": dest.name,
            "chunks": len(chunks),
            "ids_created": len(ids),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(exc)}") from exc