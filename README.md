# 🔍 RAG Engine

A production-grade **Retrieval-Augmented Generation (RAG)** API built with FastAPI, LangChain, and Groq. Designed to answer questions over your own documents using state-of-the-art retrieval techniques.

Built by [Sebastián Miranda](https://github.com/sebastianmiranda) as part of an AI Engineering portfolio.

---

## 🏗️ Architecture

```
PDF Upload
    ↓
pdfmux (OCR + text extraction)
    ↓
RecursiveCharacterTextSplitter (chunking)
    ↓
HuggingFace Multilingual Embeddings
    ↓
ChromaDB (persistent vector store)
    ↓
Query → Guardrails → Semantic Cache
    ↓
Hybrid Search (BM25 + Semantic, k=15)
    ↓
MultiQueryRetriever (3 query variations)
    ↓
BGE Reranker (top 4 chunks)
    ↓
Groq/Llama 3.1 → Response
    ↓
Langfuse (observability)
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| API Framework | FastAPI |
| LLM | Groq (Llama 3.1 8B) |
| Embeddings | HuggingFace `paraphrase-multilingual-MiniLM-L12-v2` |
| Vector Store | ChromaDB (persistent) |
| PDF Processing | pdfmux (OCR + digital) |
| Retrieval | Hybrid Search (BM25 + Semantic) |
| Reranking | BAAI/bge-reranker-base |
| Observability | Langfuse |
| Evaluation | RAGAS |
| Rate Limiting | slowapi |

---

## ✨ Features

- **Advanced RAG Pipeline** — Multi-Query Retriever + Hybrid Search + BGE Reranker
- **OCR Support** — Processes both digital and scanned PDFs via pdfmux
- **Semantic Cache** — Reduces LLM calls 60-80% for similar queries (ChromaDB persistent)
- **Input Guardrails** — Length validation, prompt injection detection, domain validation
- **API Key Authentication** — Secure all endpoints
- **Rate Limiting** — Prevent API abuse
- **Observability** — Full pipeline tracing with Langfuse
- **RAGAS Evaluation** — Automated RAG quality metrics

---

## 📋 Requirements

- Python 3.11+
- Groq API Key (free at [console.groq.com](https://console.groq.com))
- Langfuse Account (free at [langfuse.com](https://langfuse.com))

---

## 🚀 Installation

```bash
# 1. Clone the repository
git clone https://github.com/sebastianmiranda/rag-engine.git
cd rag-engine

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Apply Langfuse patch (known compatibility fix)
python patch_ragas.py

# 5. Configure environment variables
cp .env.example .env
# Edit .env with your API keys
```

---

## ⚙️ Environment Variables

Create a `.env` file in the root directory:

```env
# LLM
GROQ_API_KEY=gsk_your_key_here

# API Security
API_KEY=your_generated_api_key

# Observability
LANGFUSE_PUBLIC_KEY=pk-lf-your_key
LANGFUSE_SECRET_KEY=sk-lf-your_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Generate a secure API key:
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

---

## ▶️ Running the API

```bash
uvicorn app.main:app --reload
```

API available at `http://localhost:8000`  
Interactive docs at `http://localhost:8000/docs`

---

## 📡 API Endpoints

All endpoints require the `X-API-Key` header.

### Health Check
```
GET /api/v1/health
```
Returns system status and cache statistics.

### Upload Document
```
POST /api/v1/documents/upload
Content-Type: multipart/form-data

file: your_document.pdf
```
Processes and indexes a PDF (digital or scanned). Automatically clears semantic cache.

**Rate limit:** 5 requests/minute

### List Documents
```
GET /api/v1/documents
```
Returns list of indexed documents.

**Rate limit:** 30 requests/minute

### Chat
```
POST /api/v1/chat
Content-Type: application/json

{
  "question": "What is the main topic of the document?"
}
```
Returns an answer based exclusively on indexed documents.

**Rate limit:** 10 requests/minute

**Example response:**
```json
{
  "question": "What is the main topic of the document?",
  "answer": "The document is about...",
  "status": "success"
}
```

---

## 📊 Evaluation Results (RAGAS)

Evaluated on a digital PDF document:

| Metric | Score |
|---|---|
| Faithfulness | 1.0 |
| Context Precision | 1.0 |
| Context Recall | 1.0 |
| Answer Relevancy | 0.84 |

---

## ⚠️ Known Limitations

- **Scanned PDFs** — OCR quality depends on scan resolution. Poor quality scans may result in incomplete text extraction.
- **Mixed queries** — Queries combining legitimate content with malicious intent may bypass the domain guardrail. The output guardrail acts as a second line of defense.
- **Answer Relevancy metric** — RAGAS answer relevancy scores may be lower for short, direct answers due to embedding model limitations.
- **Semantic Cache** — Cache is cleared on every document upload to avoid stale responses.
- **LLM Variability** — RAGAS evaluation scores may vary between runs due to LLM non-determinism with Groq.

---

## 🔮 Production Roadmap

For scaling to production with high volume:

```
Vector Store:     ChromaDB → Pinecone / Qdrant Cloud
LLM:              Groq → OpenAI GPT-4o / Azure OpenAI
Embeddings:       HuggingFace → OpenAI text-embedding-3-large
Cache:            In-memory ChromaDB → Redis
Deployment:       Local → Docker + Kubernetes
OCR:              pdfmux → AWS Textract / Google Document AI
```

---

## 📁 Project Structure

```
rag-engine/
├── app/
│   ├── api/
│   │   └── routes.py          # API endpoints
│   ├── core/
│   │   ├── cache.py           # Semantic cache
│   │   ├── chain.py           # RAG chain
│   │   ├── config.py          # Configuration
│   │   ├── guardrails.py      # Input/output guardrails
│   │   ├── ingestion.py       # PDF processing
│   │   ├── retriever.py       # Hybrid retrieval pipeline
│   │   └── security.py        # API key authentication
│   └── main.py                # FastAPI entry point
├── data/
│   └── documents/             # PDF storage
├── vectorstore/               # ChromaDB persistent storage
├── evaluate.py                # RAGAS evaluation script
├── patch_ragas.py             # Langfuse compatibility patch
├── requirements.txt
└── README.md
```

---

## 👤 Author

**Sebastián Miranda**  
Junior AI Engineer | Jujuy, Argentina  
Building production-grade AI systems

---

