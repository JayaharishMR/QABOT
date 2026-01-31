# tests/test_embeddings.py
import pytest
from unittest.mock import patch, Mock
from src.embeddings import EmbeddingGenerator


class TestEmbeddingGenerator:
    @patch('src.embeddings.OpenAI')
    def test_generate_single_embedding(self, mock_openai_class):
        """Test generating embedding for single text."""
        # Setup mock
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1] * 1536)]
        mock_client.embeddings.create.return_value = mock_response

        generator = EmbeddingGenerator()
        embeddings = generator.generate(["Hello world"])

        assert len(embeddings) == 1
        assert len(embeddings[0]) == 1536
        mock_client.embeddings.create.assert_called_once()

    @patch('src.embeddings.OpenAI')
    def test_generate_batch_embeddings(self, mock_openai_class):
        """Test generating embeddings for multiple texts."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1] * 1536) for _ in range(3)]
        mock_client.embeddings.create.return_value = mock_response

        generator = EmbeddingGenerator()
        texts = ["Text 1", "Text 2", "Text 3"]
        embeddings = generator.generate(texts)

        assert len(embeddings) == 3

    @patch('src.embeddings.OpenAI')
    def test_empty_input_returns_empty_list(self, mock_openai_class):
        """Test that empty input returns empty list."""
        generator = EmbeddingGenerator()
        embeddings = generator.generate([])

        assert embeddings == []
