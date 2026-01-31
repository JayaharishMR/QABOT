# tests/test_vectorstore.py
import pytest
import tempfile
import shutil
from src.vectorstore import VectorStore


class TestVectorStore:
    @pytest.fixture
    def temp_db_path(self):
        """Create temporary directory for test database."""
        path = tempfile.mkdtemp()
        yield path
        shutil.rmtree(path)

    def test_add_and_search(self, temp_db_path):
        """Test adding documents and searching."""
        store = VectorStore(persist_path=temp_db_path)

        # Add documents - use truly different embeddings (different directions)
        texts = ["FastAPI is a web framework", "Python is a programming language"]
        # First embedding: mostly 0.1 with a distinctive pattern at the start
        embedding1 = [0.9] + [0.1] * 1535
        # Second embedding: different direction
        embedding2 = [0.1] + [0.9] * 1535
        embeddings = [embedding1, embedding2]
        metadatas = [
            {"source_url": "https://example.com/1", "title": "FastAPI"},
            {"source_url": "https://example.com/2", "title": "Python"}
        ]

        store.add(texts=texts, embeddings=embeddings, metadatas=metadatas)

        # Search with embedding similar to first document
        results = store.search(query_embedding=embedding1, k=1)

        assert len(results) == 1
        assert "FastAPI" in results[0]["text"]

    def test_count(self, temp_db_path):
        """Test document count."""
        store = VectorStore(persist_path=temp_db_path)

        assert store.count() == 0

        store.add(
            texts=["Test document"],
            embeddings=[[0.1] * 1536],
            metadatas=[{"source_url": "https://example.com", "title": "Test"}]
        )

        assert store.count() == 1

    def test_clear(self, temp_db_path):
        """Test clearing the store."""
        store = VectorStore(persist_path=temp_db_path)

        store.add(
            texts=["Test document"],
            embeddings=[[0.1] * 1536],
            metadatas=[{"source_url": "https://example.com", "title": "Test"}]
        )

        assert store.count() == 1
        store.clear()
        assert store.count() == 0
