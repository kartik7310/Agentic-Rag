from inspect import EndOfBlock
from pathlib import Path
from typing import Iterable
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader,TextLoader
from docx import Document as DocxDocument

print("ingestion into ingestion file ")

file_format = {".pdf",".docx",".md",".txt"}

def load_file(path:Path)->list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(path)).load()
    elif suffix in {".md","txt"}:
        return TextLoader(str(path),encoding="utf-8").load()
    elif suffix == ".docx":
        doc =  DocxDocument(path).load()
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [Document(page_content=text, metadata={"source": str(path)})]
    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_documents(docs: Iterable[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120, add_start_index=True)
    return splitter.split_documents(list(docs))