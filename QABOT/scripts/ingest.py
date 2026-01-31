# scripts/ingest.py
"""
Ingestion pipeline: crawl → chunk → embed → store
Run this once to populate the vector database.
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.crawler import Crawler
from src.chunker import Chunker, Chunk
from src.embeddings import EmbeddingGenerator
from src.vectorstore import VectorStore


def main():
    print("=" * 50)
    print("RAG Q&A Bot - Ingestion Pipeline")
    print("=" * 50)

    # Step 1: Crawl
    print("\n[1/4] Crawling FastAPI documentation...")
    crawler = Crawler(
        base_url="https://fastapi.tiangolo.com/",
        max_pages=30,
        delay=1.0
    )
    pages = crawler.crawl()
    print(f"Crawled {len(pages)} pages")

    # Step 2: Chunk
    print("\n[2/4] Chunking text...")
    chunker = Chunker(chunk_size=500, overlap=50)
    all_chunks: list[Chunk] = []

    for page in pages:
        chunks = chunker.chunk_text(
            text=page.content,
            source_url=page.url,
            title=page.title
        )
        all_chunks.extend(chunks)

    print(f"Created {len(all_chunks)} chunks")

    # Step 3: Generate embeddings
    print("\n[3/4] Generating embeddings...")
    generator = EmbeddingGenerator()
    texts = [chunk.text for chunk in all_chunks]
    embeddings = generator.generate(texts)
    print(f"Generated {len(embeddings)} embeddings")

    # Step 4: Store in vector database
    print("\n[4/4] Storing in vector database...")
    store = VectorStore()
    store.clear()  # Clear existing data

    metadatas = [
        {
            "source_url": chunk.source_url,
            "title": chunk.title,
            "chunk_index": chunk.chunk_index
        }
        for chunk in all_chunks
    ]

    store.add(texts=texts, embeddings=embeddings, metadatas=metadatas)
    print(f"Stored {store.count()} documents")

    print("\n" + "=" * 50)
    print("Ingestion complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()
