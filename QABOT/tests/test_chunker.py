# tests/test_chunker.py
import pytest
from src.chunker import Chunker, Chunk


class TestChunker:
    def test_clean_text(self):
        """Test text cleaning."""
        chunker = Chunker(chunk_size=500, overlap=50)
        dirty_text = "Hello   world\n\n\nThis   has  extra   spaces."
        clean = chunker.clean_text(dirty_text)

        assert "   " not in clean
        assert "\n\n\n" not in clean

    def test_chunk_short_text(self):
        """Short text should produce single chunk."""
        chunker = Chunker(chunk_size=500, overlap=50)
        chunks = chunker.chunk_text(
            text="This is a short text.",
            source_url="https://example.com",
            title="Test"
        )

        assert len(chunks) == 1
        assert chunks[0].text == "This is a short text."
        assert chunks[0].source_url == "https://example.com"
        assert chunks[0].chunk_index == 0

    def test_chunk_long_text_with_overlap(self):
        """Long text should be split with overlap."""
        chunker = Chunker(chunk_size=50, overlap=10)
        # Create text that will need multiple chunks
        text = " ".join(["word"] * 100)
        chunks = chunker.chunk_text(text, "https://example.com", "Test")

        assert len(chunks) > 1
        # Check chunk indices are sequential
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_chunks_preserve_metadata(self):
        """Each chunk should have correct metadata."""
        chunker = Chunker(chunk_size=50, overlap=10)
        text = " ".join(["word"] * 100)
        chunks = chunker.chunk_text(text, "https://example.com/page", "Page Title")

        for chunk in chunks:
            assert chunk.source_url == "https://example.com/page"
            assert chunk.title == "Page Title"
