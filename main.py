from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path

import chromadb
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    Docx2txtLoader, PyMuPDFLoader, TextLoader,
)
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
UPLOAD_DIR = BASE / "uploads"
VECTOR_DIR = BASE / "vectordb"
UPLOAD_DIR.mkdir(exist_ok=True)
VECTOR_DIR.mkdir(exist_ok=True)

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}

# ── RAG components (initialised once) ─────────────────────────────────────────
@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    client = chromadb.PersistentClient(path=str(VECTOR_DIR))
    return Chroma(
        client=client,
        collection_name="rag_demo",
        embedding_function=embeddings,
    )

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="RAG Demo")
app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")

@app.get("/", response_class=HTMLResponse)
def root():
    return FileResponse(str(BASE / "static" / "index.html"))

# ── Upload ─────────────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED:
        raise HTTPException(status_code=415, detail=f"Unsupported type. Use: {sorted(SUPPORTED)}")

    dest = UPLOAD_DIR / Path(file.filename).name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    # Load
    if ext == ".pdf":
        docs = PyMuPDFLoader(str(dest)).load()
    elif ext == ".docx":
        docs = Docx2txtLoader(str(dest)).load()
    else:
        docs = TextLoader(str(dest), encoding="utf-8").load()

    for d in docs:
        d.metadata["filename"] = file.filename

    # Chunk
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=600, chunk_overlap=80
    ).split_documents(docs)

    # Embed + persist
    get_vectorstore().add_documents(chunks)

    return {"filename": file.filename, "chunks": len(chunks), "pages": len(docs)}


@app.get("/documents")
def list_documents():
    files = [
        {"name": f.name, "size_kb": round(f.stat().st_size / 1024, 1)}
        for f in UPLOAD_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED
    ]
    return {"files": files}


# ── Chat ───────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(req: ChatRequest):
    vs = get_vectorstore()

    # Check collection is non-empty
    try:
        results = vs.similarity_search_with_score(req.question, k=4)
    except Exception:
        results = []

    if not results:
        return {
            "answer": "No documents indexed yet. Upload a file first, then ask your question.",
            "sources": [],
            "chunks": [],
        }

    # Filter out low-confidence chunks (cosine distance > 0.6)
    good = [(doc, score) for doc, score in results if score < 0.6]
    if not good:
        good = results[:3]  # fallback: always return something

    docs = [doc for doc, _ in good]
    scores = [round(float(score), 3) for _, score in good]
    sources = sorted({d.metadata.get("filename", "Unknown") for d in docs})
    chunks = [d.page_content for d in docs]

    answer = _build_answer(req.question, chunks, sources)

    return {"answer": answer, "sources": sources, "chunks": chunks, "scores": scores}


def _build_answer(question: str, chunks: list[str], sources: list[str]) -> str:
    combined = "\n\n".join(
        f"[{i+1}] {c.strip()}" for i, c in enumerate(chunks)
    )
    src = ", ".join(f"**{s}**" for s in sources)
    return (
        f"### Retrieved from {src}\n\n"
        f"{combined}\n\n"
        f"---\n"
        f"*RAG pipeline: query embedded → top chunks retrieved → answer grounded in your documents.*"
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
