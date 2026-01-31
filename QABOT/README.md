# RAG Q&A Bot

A Q&A support bot that uses Retrieval Augmented Generation (RAG) to answer questions about FastAPI documentation.

## Features

- Web crawler for FastAPI documentation
- Text chunking with token-based splitting
- OpenAI embeddings for semantic search
- ChromaDB vector database for storage
- Anthropic Claude for answer generation
- FastAPI REST API

## Setup

1. Clone the repository
2. Create virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create `.env` file with your API keys:
   ```bash
   cp .env.example .env
   # Edit .env and add your keys
   ```

## Usage

### 1. Ingest Data

Run the ingestion pipeline to crawl FastAPI docs and build the vector database:

```bash
python scripts/ingest.py
```

This will:
- Crawl ~30 pages from fastapi.tiangolo.com
- Chunk the text into ~500 token segments
- Generate embeddings using OpenAI
- Store everything in ChromaDB

### 2. Start the API

```bash
uvicorn src.api:app --reload
```

The API will be available at http://localhost:8000

### 3. API Endpoints

#### Health Check
```bash
curl http://localhost:8000/health
```

#### Search (retrieval only)
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "path parameters", "k": 5}'
```

#### Ask (full RAG)
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I define path parameters in FastAPI?"}'
```

## Project Structure

```
QABOT/
├── src/
│   ├── crawler.py      # Web crawler
│   ├── chunker.py      # Text chunking
│   ├── embeddings.py   # OpenAI embeddings
│   ├── vectorstore.py  # ChromaDB operations
│   └── api.py          # FastAPI endpoints
├── scripts/
│   └── ingest.py       # Ingestion pipeline
├── tests/              # Test files
├── data/               # ChromaDB storage (gitignored)
└── docs/plans/         # Design documents
```

## Running Tests

```bash
pytest tests/ -v
```
