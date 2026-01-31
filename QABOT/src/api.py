# src/api.py
import os
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
from anthropic import Anthropic
from dotenv import load_dotenv

from src.vectorstore import VectorStore
from src.embeddings import EmbeddingGenerator

load_dotenv()

app = FastAPI(
    title="RAG Q&A Bot",
    description="Q&A bot for FastAPI documentation using RAG",
    version="1.0.0"
)

# Initialize components
vector_store = VectorStore()
embedding_generator = EmbeddingGenerator()
anthropic_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


# Request/Response models
class SearchRequest(BaseModel):
    query: str
    k: int = 5

    @field_validator('query')
    @classmethod
    def query_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Query cannot be empty')
        return v.strip()


class SearchResult(BaseModel):
    text: str
    url: str
    score: float


class SearchResponse(BaseModel):
    results: List[SearchResult]


class AskRequest(BaseModel):
    question: str

    @field_validator('question')
    @classmethod
    def question_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Question cannot be empty')
        return v.strip()


class AskResponse(BaseModel):
    answer: str
    sources: List[str]


class HealthResponse(BaseModel):
    status: str
    documents_count: int


# Endpoints
@app.get("/health", response_model=HealthResponse)
def health():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        documents_count=vector_store.count()
    )


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    """Search for relevant documents without LLM generation."""
    try:
        # Generate embedding for query
        query_embedding = embedding_generator.generate_single(request.query)

        # Search vector store
        results = vector_store.search(query_embedding, k=request.k)

        # Format results
        search_results = [
            SearchResult(
                text=r["text"],
                url=r["metadata"].get("source_url", ""),
                score=r["score"]
            )
            for r in results
        ]

        return SearchResponse(results=search_results)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer a question using RAG."""
    try:
        # Check if we have documents
        if vector_store.count() == 0:
            raise HTTPException(
                status_code=503,
                detail="Vector store is empty. Please run the ingestion script first."
            )

        # Generate embedding for question
        query_embedding = embedding_generator.generate_single(request.question)

        # Retrieve relevant chunks
        results = vector_store.search(query_embedding, k=5)

        if not results:
            return AskResponse(
                answer="I don't have enough information to answer this question.",
                sources=[]
            )

        # Build context from retrieved chunks
        context_parts = []
        sources = set()
        for r in results:
            context_parts.append(r["text"])
            if r["metadata"].get("source_url"):
                sources.add(r["metadata"]["source_url"])

        context = "\n\n---\n\n".join(context_parts)

        # Build prompt
        prompt = f"""You are a helpful assistant answering questions about FastAPI.
Use ONLY the following context to answer. If the context doesn't contain enough information, say "I don't have enough information to answer this question."

Context:
---
{context}
---

Question: {request.question}

Provide a clear, concise answer and cite which sources you used."""

        # Call Anthropic
        message = anthropic_client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        answer = message.content[0].text

        return AskResponse(
            answer=answer,
            sources=list(sources)
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {str(e)}")
