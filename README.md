# HR AI Assistant — RAG Demo

A minimal, fully local **Retrieval-Augmented Generation (RAG)** web app.  
Upload any document → ask questions → get answers grounded in your content.

No cloud API. No paid services. Runs entirely on your machine.

---

## What It Demonstrates

| Feature | Detail |
|---|---|
| **RAG Pipeline** | Upload → Chunk → Embed → Store → Retrieve → Answer |
| **Local Embeddings** | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, no GPU needed) |
| **Vector Store** | ChromaDB persisted to disk |
| **Simple Web UI** | Single HTML file, no framework, no build step |

---

## Stack

- **Backend** — FastAPI + uvicorn (`main.py` — single file)
- **Frontend** — Vanilla HTML/CSS/JS (`static/index.html` — single file)
- **Embeddings** — fastembed (downloads ~70MB ONNX model on first run)
- **Vector DB** — ChromaDB
- **Document loaders** — PyMuPDF (PDF), Docx2txt (DOCX), TextLoader (TXT/MD)

---

## Setup & Run

```bash
# 1. Clone
git clone https://github.com/writersrinivasan/hraiassistant.git
cd hraiassistant

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python main.py
```

Open **http://localhost:8000** in your browser.

> On first document upload, fastembed downloads the embedding model (~70MB). Subsequent runs are instant.

---

## How to Use

1. **Upload** a PDF, DOCX, TXT, or MD file using the right panel
2. **Ask** any question about the document in the chat
3. **Click "Show retrieved chunks"** on any answer to see exactly which passages were pulled from ChromaDB — this is the RAG pipeline made visible

---

## Project Structure

```
├── main.py              # Entire backend — FastAPI + RAG logic
├── static/
│   └── index.html       # Entire frontend — vanilla JS + CSS
├── requirements.txt
└── README.md
```

Uploads and vector data are created at runtime and excluded from version control.
