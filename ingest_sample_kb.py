from pathlib import Path
from app.core.config import get_settings
from app.services.ingestion import load_file,chunk_documents
from app.rag.vectorstore import add_documents

settings = get_settings()
folder = Path(settings.SAMPLE_KB_DIR)
files = [p for p in folder.iterdir() if p.is_file()]
all_docs = []
for file in files:
    all_docs.extend(load_file(file))

chunks = chunk_documents(all_docs)
ids = add_documents(chunks)
print(f"Successfully added {len(ids)} chunks to vectorstore")

