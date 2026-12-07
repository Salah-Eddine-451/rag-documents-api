# RAG Documents API

A local Retrieval-Augmented Generation (RAG) application that enables users to upload PDF documents and ask questions about their content through an interactive interface.

The application combines semantic search, locally hosted language models, and source-based answers to make document consultation more accessible and reliable.

## Features

- Upload and manage PDF documents.
- Extract text from PDF files and organize it into page-level chunks.
- Generate embeddings using BGE-M3.
- Perform semantic similarity search using ChromaDB.
- Generate answers using Qwen 2.5 through Ollama.
- Display source documents and page references.
- Refuse to answer when the available documents do not provide sufficient information.
- REST API developed with FastAPI.
- Interactive chat interface developed with Streamlit.
- Automated tests for core components and frontend behavior.

## Architecture

```text
                 User
                  |
                  v
          Streamlit Frontend
                  |
                  v
             FastAPI
                  |
          Document Processing
                  |
             PDF Loader
                  |
             Text Chunker
                  |
                  v
          BGE-M3 Embeddings
                  |
                  v
             ChromaDB
                  |
           Semantic Search
                  |
                  v
          Retrieved Context
                  |
                  v
          Qwen 2.5 via Ollama
                  |
                  v
       Answer + Source References
```

## Tech Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | Streamlit |
| LLM | Qwen 2.5 (1.5B) |
| Embeddings | BGE-M3 |
| Vector Database | ChromaDB |
| LLM Runtime | Ollama |
| Testing | Pytest |

## Requirements

- Python
- Ollama
- Git

The application uses locally hosted models through Ollama.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Salah-Eddine-451/rag-documents-api.git
cd rag-documents-api
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install and prepare Ollama models

Install Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull bge-m3
ollama pull qwen2.5:1.5b
```

Make sure the Ollama service is running before starting the application.

## Running the Application

The backend and frontend must run in separate terminals.

### Terminal 1 — FastAPI Backend

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

### Terminal 2 — Streamlit Frontend

```powershell
python -m streamlit run frontend.py
```

Open the application at:

http://localhost:8501

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API availability |
| POST | `/documents` | Upload a PDF document |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{document_id}` | Delete a document |
| POST | `/ask` | Ask a question about indexed documents |

### Example: Ask a Question

Request:

```json
{
  "question": "What are the main financial risks?",
  "top_k": 4
}
```

The response includes:

- Generated answer.
- Refusal status.
- Retrieved source references.
- Document filenames and page numbers.
- Retrieval information.

## Testing

Run the automated test suite:

```powershell
python -m pytest -q
```

The project passed 505 automated tests in the local validation environment.

## Limitations

- PDF text extraction only; scanned documents requiring OCR are not supported.
- Answers depend on the content and quality of the uploaded documents.
- Language models run locally through Ollama.
- The application is designed as a local prototype and does not currently provide a production authentication system.
- Conversation history is maintained within the frontend session.

## Project Structure

```text
rag-documents-api/
├── app/
│   ├── chunker.py
│   ├── config.py
│   ├── llm_client.py
│   ├── main.py
│   ├── pdf_loader.py
│   ├── rag_service.py
│   ├── schemas.py
│   └── vector_store.py
├── tests/
├── .streamlit/
│   └── config.toml
├── frontend.py
├── frontend_utils.py
├── requirements.txt
├── pytest.ini
└── README.md
```

## Author

**Salah-Eddine Kadiri**

AI Developer | Data Science | Generative AI | RAG

GitHub: https://github.com/Salah-Eddine-451

---

This project was developed as a practical implementation of document-based question answering using Retrieval-Augmented Generation and locally hosted language models.
