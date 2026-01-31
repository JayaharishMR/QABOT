# src/chunker.py
from dataclasses import dataclass
from typing import List
import re

import tiktoken


@dataclass
class Chunk:
    text: str
    source_url: str
    title: str
    chunk_index: int


class Chunker:
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def clean_text(self, text: str) -> str:
        """Clean text by normalizing whitespace."""
        # Replace multiple newlines with single newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Replace multiple spaces with single space
        text = re.sub(r' {2,}', ' ', text)
        # Strip leading/trailing whitespace
        return text.strip()

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using tiktoken."""
        return len(self.encoder.encode(text))

    def chunk_text(self, text: str, source_url: str, title: str) -> List[Chunk]:
        """Split text into chunks with overlap."""
        text = self.clean_text(text)

        # If text is short enough, return as single chunk
        if self.count_tokens(text) <= self.chunk_size:
            return [Chunk(text=text, source_url=source_url, title=title, chunk_index=0)]

        chunks: List[Chunk] = []

        # Split into sentences for better chunking
        sentences = re.split(r'(?<=[.!?])\s+', text)

        current_chunk: List[str] = []
        current_tokens = 0

        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)

            # If single sentence is too long, split by words
            if sentence_tokens > self.chunk_size:
                # Save current chunk first
                if current_chunk:
                    chunk_text = ' '.join(current_chunk)
                    chunks.append(Chunk(
                        text=chunk_text,
                        source_url=source_url,
                        title=title,
                        chunk_index=len(chunks)
                    ))
                    current_chunk = []
                    current_tokens = 0

                # Split long sentence by words
                words = sentence.split()
                word_chunk: List[str] = []
                word_tokens = 0

                for word in words:
                    word_token_count = self.count_tokens(word + ' ')
                    if word_tokens + word_token_count > self.chunk_size and word_chunk:
                        chunks.append(Chunk(
                            text=' '.join(word_chunk),
                            source_url=source_url,
                            title=title,
                            chunk_index=len(chunks)
                        ))
                        # Keep overlap
                        overlap_words = word_chunk[-10:] if len(word_chunk) > 10 else []
                        word_chunk = overlap_words + [word]
                        word_tokens = self.count_tokens(' '.join(word_chunk))
                    else:
                        word_chunk.append(word)
                        word_tokens += word_token_count

                if word_chunk:
                    current_chunk = word_chunk
                    current_tokens = word_tokens
                continue

            # Check if adding this sentence exceeds chunk size
            if current_tokens + sentence_tokens > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                chunks.append(Chunk(
                    text=chunk_text,
                    source_url=source_url,
                    title=title,
                    chunk_index=len(chunks)
                ))

                # Start new chunk with overlap from end of previous
                overlap_sentences = current_chunk[-2:] if len(current_chunk) > 2 else []
                current_chunk = overlap_sentences + [sentence]
                current_tokens = self.count_tokens(' '.join(current_chunk))
            else:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens

        # Don't forget the last chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append(Chunk(
                text=chunk_text,
                source_url=source_url,
                title=title,
                chunk_index=len(chunks)
            ))

        return chunks
