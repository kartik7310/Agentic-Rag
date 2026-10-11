import time
from hashlib import sha256
from pathlib import Path
from langchain_core.documents import Document
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import JinaEmbeddings
from app.core.config import get_settings

settings = get_settings()

_embeddings = None
_vectorstore = None

EMBEDDING_DIMENSIONS = {
    "jina-embeddings-v3": 1024,  
}

def get_embedding_dimension(
    model_name: str | None = None,
) -> int:
    name = (
        model_name or settings.EMBEDDING_MODEL or ""
    ).strip().lower()

    if not name:
        raise RuntimeError(
            "Embedding model is not configured"
        )

    if name == "jina-embeddings-v2-base-en":
        return 768

    raise ValueError(
        f"Unsupported Jina embedding model: {name}"
    )

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        if not settings.JINA_API_KEY:
            raise RuntimeError("JINA_API_KEY is missing")
        _embeddings = JinaEmbeddings(
            jina_api_key=settings.JINA_API_KEY,
            model_name=settings.EMBEDDING_MODEL,
        )
    return _embeddings


def ensure_index():
    if not settings.PINECONE_DB_KEY:
        raise RuntimeError("PINECONE_API_KEY is missing")

    desired_dimension = get_embedding_dimension()
    pc = Pinecone(api_key=settings.PINECONE_DB_KEY)
    names = [x["name"] for x in pc.list_indexes()]

    if settings.PINECONE_INDEX_NAME in names:
        index_info = pc.describe_index(settings.PINECONE_INDEX_NAME)
        current_dimension = getattr(index_info, "dimension", None)
        if current_dimension is None and isinstance(index_info, dict):
            current_dimension = index_info.get("dimension")

        if current_dimension is not None and current_dimension != desired_dimension:
            pc.delete_index(name=settings.PINECONE_INDEX_NAME)
            while settings.PINECONE_INDEX_NAME in [x["name"] for x in pc.list_indexes()]:
                time.sleep(1)

    if settings.PINECONE_INDEX_NAME not in [x["name"] for x in pc.list_indexes()]:
        pc.create_index(
            name=settings.PINECONE_INDEX_NAME,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(settings.PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(1)

    return pc.Index(settings.PINECONE_INDEX_NAME)



def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        index = ensure_index()
        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            namespace=settings.PINECONE_NAMESPACE,
        )
    return _vectorstore

def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": settings.TOP_K})


def generate_chunk_id(chunk: Document) -> str:
    source = str(chunk.metadata.get("source", "doc"))
    content = chunk.page_content

    source_name = Path(source).stem
    content_hash = sha256(content.encode()).hexdigest()[:12]

    return f"{source_name}_{content_hash}"


def add_documents(chunks: list[Document]) -> list[str]:
    if not chunks:
        return []

    store = get_vectorstore()

    ids = [
        sha256(
            f"{chunk.metadata.get('source', 'doc')}_{chunk.page_content}".encode()
        ).hexdigest()
        for chunk in chunks
    ]

    store.add_documents(chunks, ids=ids)
    return ids

def clear_vectorstore() -> None:
    index = ensure_index()
    index.delete(
        delete_all=True,
        namespace=settings.PINECONE_NAMESPACE,
    )
    print("Vector store cleared.")