# src/embeddings.py
import os
from typing import List
import time

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class EmbeddingGenerator:
    def __init__(self, model: str = "text-embedding-3-small", batch_size: int = 100):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.batch_size = batch_size

    def generate(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        if not texts:
            return []

        all_embeddings: List[List[float]] = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]

            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch
                )

                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)

                # Rate limit protection
                if i + self.batch_size < len(texts):
                    time.sleep(0.1)

            except Exception as e:
                print(f"Error generating embeddings for batch {i}: {e}")
                # Retry with exponential backoff
                for attempt in range(3):
                    time.sleep(2 ** attempt)
                    try:
                        response = self.client.embeddings.create(
                            model=self.model,
                            input=batch
                        )
                        batch_embeddings = [item.embedding for item in response.data]
                        all_embeddings.extend(batch_embeddings)
                        break
                    except Exception:
                        if attempt == 2:
                            raise

        return all_embeddings

    def generate_single(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        embeddings = self.generate([text])
        return embeddings[0] if embeddings else []
