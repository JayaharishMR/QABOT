# tests/test_api.py
import sys
import pytest
from unittest.mock import patch, Mock, MagicMock

# Create mocks for the dependencies
mock_store = Mock()
mock_store.count.return_value = 100
mock_store.search.return_value = [
    {"text": "FastAPI is a modern web framework", "metadata": {"source_url": "https://fastapi.tiangolo.com/"}, "score": 0.9}
]

mock_embed = Mock()
mock_embed.generate_single.return_value = [0.1] * 1536

mock_anthropic_client = Mock()
mock_message = Mock()
mock_message.content = [Mock(text="FastAPI is a web framework for building APIs.")]
mock_anthropic_client.messages.create.return_value = mock_message

# Mock the classes before importing
mock_vector_store_class = Mock(return_value=mock_store)
mock_embedding_class = Mock(return_value=mock_embed)
mock_anthropic_class = Mock(return_value=mock_anthropic_client)

# Patch at the source modules before api is imported
with patch.dict('sys.modules', {
    'src.vectorstore': MagicMock(VectorStore=mock_vector_store_class),
    'src.embeddings': MagicMock(EmbeddingGenerator=mock_embedding_class),
}):
    with patch('anthropic.Anthropic', mock_anthropic_class):
        from src.api import app

from fastapi.testclient import TestClient


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "documents_count" in data


class TestSearchEndpoint:
    def test_search_returns_results(self, client):
        response = client.post("/search", json={"query": "what is fastapi", "k": 5})
        assert response.status_code == 200
        data = response.json()
        assert "results" in data

    def test_search_empty_query_fails(self, client):
        response = client.post("/search", json={"query": "", "k": 5})
        assert response.status_code == 422


class TestAskEndpoint:
    def test_ask_returns_answer(self, client):
        response = client.post("/ask", json={"question": "What is FastAPI?"})
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data

    def test_ask_empty_question_fails(self, client):
        response = client.post("/ask", json={"question": ""})
        assert response.status_code == 422
