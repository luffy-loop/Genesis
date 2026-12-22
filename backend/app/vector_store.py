import hashlib
import json
import re
from pathlib import Path

import faiss
import numpy as np
from google import genai
from google.genai import types

from .document import DocumentChunk, chunk_pages, extract_pages


_LOCAL_FEATURES = 4096
_LOCAL_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "does", "for",
    "from", "how", "i", "in", "is", "it", "of", "on", "or", "the", "this",
    "to", "what", "with", "you",
})
_LOCAL_TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")


def _local_embed(texts: list[str]) -> np.ndarray:
    vectors = np.zeros((len(texts), _LOCAL_FEATURES), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in _LOCAL_TOKEN_PATTERN.findall(text.casefold()):
            if token in _LOCAL_STOP_WORDS:
                continue
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            column = int.from_bytes(digest, byteorder="little") % _LOCAL_FEATURES
            vectors[row, column] += 1
    faiss.normalize_L2(vectors)
    return vectors


class RegulationsIndex:
    def __init__(
        self,
        client: genai.Client,
        pdf_path: Path,
        index_dir: Path,
        embedding_model: str,
    ) -> None:
        self.client = client
        self.pdf_path = pdf_path
        self.index_dir = index_dir
        self.embedding_model = embedding_model
        self.index: faiss.Index | None = None
        self.chunks: list[DocumentChunk] = []
        self.embedding_mode = "gemini"

    @property
    def ready(self) -> bool:
        return self.index is not None and bool(self.chunks)

    def load_or_build(self) -> None:
        index_file = self.index_dir / "regulations.faiss"
        metadata_file = self.index_dir / "chunks.json"
        source_hash = hashlib.sha256(self.pdf_path.read_bytes()).hexdigest()
        if index_file.is_file() and metadata_file.is_file():
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            if (
                metadata.get("source_sha256") == source_hash
                and metadata.get("embedding_model") == self.embedding_model
            ):
                self.chunks = [DocumentChunk(**item) for item in metadata["chunks"]]
                self.index = faiss.read_index(str(index_file))
                if self.index.ntotal == len(self.chunks):
                    self.embedding_mode = metadata.get("embedding_mode", "gemini")
                    return

        pages = extract_pages(self.pdf_path)
        self.chunks = chunk_pages(pages)
        vectors = self._embed([chunk.text for chunk in self.chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_file))
        metadata_file.write_text(
            json.dumps({
                "source_sha256": source_hash,
                "embedding_model": self.embedding_model,
                "embedding_mode": self.embedding_mode,
                "chunks": [chunk.__dict__ for chunk in self.chunks],
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _embed(self, texts: list[str]) -> np.ndarray:
        try:
            array = self._embed_with_gemini(texts)
            self.embedding_mode = "gemini"
            return array
        except Exception:
            self.embedding_mode = "local"
            return _local_embed(texts)

    def _embed_with_gemini(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            response = self.client.models.embed_content(
                model=self.embedding_model,
                contents=texts[start : start + 64],
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            if not response.embeddings:
                raise RuntimeError("Gemini returned no embeddings for the regulations document.")
            vectors.extend(
                [float(value) for value in embedding.values]
                for embedding in response.embeddings
                if embedding.values
            )
        if len(vectors) != len(texts):
            raise RuntimeError("Gemini returned an incomplete set of document embeddings.")
        array = np.asarray(vectors, dtype=np.float32)
        faiss.normalize_L2(array)
        return array

    def retrieve(self, question: str, limit: int = 5) -> list[tuple[DocumentChunk, float]]:
        if not self.ready or self.index is None:
            raise RuntimeError("The regulations index has not been initialized.")
        if self.embedding_mode == "local":
            query = _local_embed([question])
        else:
            try:
                response = self.client.models.embed_content(
                    model=self.embedding_model,
                    contents=question,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
                )
                if not response.embeddings or not response.embeddings[0].values:
                    raise RuntimeError("Gemini returned no embedding for the question.")
                query = np.asarray([response.embeddings[0].values], dtype=np.float32)
            except Exception:
                self.embedding_mode = "local"
                query = _local_embed([question])
        faiss.normalize_L2(query)
        scores, positions = self.index.search(query, min(limit, len(self.chunks)))
        return [
            (self.chunks[int(position)], float(score))
            for position, score in zip(positions[0], scores[0])
            if position >= 0
        ]
