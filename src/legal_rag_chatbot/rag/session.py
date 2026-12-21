"""In-memory vector store for documents uploaded during a session.

Uploads are chunked and embedded here only. They are never written to Cloud Storage
or imported into the Vertex RAG corpus, and they are gone when the server stops.
"""

import threading
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from google.genai import types

from legal_rag_chatbot.ingestion.chunking import chunk_paragraphs
from legal_rag_chatbot.ingestion.extract import (
    ExtractionError,
    TextUnit,
    extract_text_units,
)
from legal_rag_chatbot.ingestion.ocr import ocr_units
from legal_rag_chatbot.rag.query import genai_client

EMBEDDING_MODEL = "text-embedding-005"
EMBED_BATCH_SIZE = 16
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain; charset=utf-8",
}

# Takes texts and a Vertex task type, returns one embedding row per text.
Embedder = Callable[[list[str], str], np.ndarray]


def embed_texts(texts: list[str], task_type: str) -> np.ndarray:
    """Embed texts with Vertex AI and return L2-normalized row vectors."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    client = genai_client()
    config = types.EmbedContentConfig(task_type=task_type)
    vectors: list[np.ndarray] = []
    dimensions: int | None = None
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=config,
        )
        embeddings = getattr(response, "embeddings", None)
        if embeddings is None:
            raise RuntimeError(
                "Ungültige Embedding-Antwort: keine Vektorwerte vorhanden."
            )
        if len(embeddings) != len(batch):
            raise RuntimeError(
                "Ungültige Embedding-Antwort: Anzahl der Vektoren stimmt "
                f"nicht mit {len(batch)} Eingabetexten überein."
            )
        for embedding in embeddings:
            values = getattr(embedding, "values", None)
            if values is None:
                raise RuntimeError(
                    "Ungültige Embedding-Antwort: ein Vektor enthält keine Werte."
                )
            try:
                vector = np.asarray(values, dtype=np.float32)
            except (TypeError, ValueError) as error:
                raise RuntimeError(
                    "Ungültige Embedding-Antwort: Vektorwerte sind nicht numerisch."
                ) from error
            if vector.size == 0:
                raise RuntimeError(
                    "Ungültige Embedding-Antwort: ein Vektor enthält keine Werte."
                )
            if vector.ndim != 1:
                raise RuntimeError(
                    "Ungültige Embedding-Antwort: Vektorwerte sind nicht eindimensional."
                )
            if dimensions is None:
                dimensions = vector.size
            elif vector.size != dimensions:
                raise RuntimeError(
                    "Ungültige Embedding-Antwort: Vektoren haben inkonsistente Dimensionen."
                )
            if not np.isfinite(vector).all():
                raise RuntimeError(
                    "Ungültige Embedding-Antwort: Vektor enthält nicht-finite Werte."
                )
            with np.errstate(over="ignore"):
                norm = np.linalg.norm(vector)
            if not np.isfinite(norm):
                raise RuntimeError(
                    "Ungültige Embedding-Antwort: Vektornorm ist nicht endlich."
                )
            if norm == 0:
                raise RuntimeError(
                    "Ungültige Embedding-Antwort: Vektor enthält einen Nullvektor."
                )
            vectors.append(vector)
    matrix = np.vstack(vectors).astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / norms


@dataclass
class SessionChunk:
    text: str
    page: int | None


@dataclass
class SessionDocument:
    id: str
    owner: str
    name: str
    media_type: str
    content: bytes
    uploaded_at: str
    chunks: list[SessionChunk]
    embeddings: np.ndarray


@dataclass
class SessionHit:
    document_id: str
    document_name: str
    page: int | None
    text: str
    score: float


class SessionStore:
    def __init__(
        self,
        embedder: Embedder = embed_texts,
        ocr: Callable[[bytes], list[TextUnit]] = ocr_units,
    ) -> None:
        self._embedder = embedder
        self._ocr = ocr
        self._documents: dict[str, SessionDocument] = {}
        self._lock = threading.Lock()

    def add(self, name: str, data: bytes, *, owner: str) -> SessionDocument:
        """Extract, chunk and embed an upload. Raises ExtractionError for unreadable files."""
        name = Path(name).name or "Dokument"
        chunks = [
            SessionChunk(text=chunk["content"], page=page)
            for page, paragraphs in extract_text_units(name, data, self._ocr)
            for chunk in chunk_paragraphs(paragraphs)
        ]
        if not chunks:
            raise ExtractionError("Im Dokument wurde kein Text gefunden.")
        document = SessionDocument(
            id=uuid.uuid4().hex,
            owner=owner,
            name=name,
            media_type=MEDIA_TYPES[Path(name).suffix.lower()],
            content=data,
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            chunks=chunks,
            embeddings=self._embedder([c.text for c in chunks], "RETRIEVAL_DOCUMENT"),
        )
        with self._lock:
            self._documents[document.id] = document
        return document

    def get(self, document_id: str, owner: str) -> SessionDocument | None:
        """The upload, but only for the user who uploaded it."""
        document = self._documents.get(document_id)
        return document if document and document.owner == owner else None

    def remove(self, document_id: str, owner: str) -> bool:
        with self._lock:
            if self.get(document_id, owner) is None:
                return False
            del self._documents[document_id]
            return True

    def full_text(
        self, document_ids: Iterable[str], max_words: int, *, owner: str
    ) -> list[SessionHit]:
        """Return all chunks of the given uploads, or [] if they exceed max_words together."""
        documents = [
            d for i in dict.fromkeys(document_ids) if (d := self.get(i, owner))
        ]
        words = sum(len(c.text.split()) for d in documents for c in d.chunks)
        if words > max_words:
            return []
        return [
            SessionHit(d.id, d.name, c.page, c.text, score=1.0)
            for d in documents
            for c in d.chunks
        ]

    def search(
        self, question: str, document_ids: Iterable[str], top_k: int, *, owner: str
    ) -> list[SessionHit]:
        """Return the chunks of the given uploads that are most similar to the question."""
        documents = [
            d for i in dict.fromkeys(document_ids) if (d := self.get(i, owner))
        ]
        if not documents:
            return []
        query = self._embedder([question], "RETRIEVAL_QUERY")[0]
        embeddings = np.vstack([d.embeddings for d in documents])
        scores = embeddings @ query
        owners = [(d, c) for d in documents for c in d.chunks]
        best = np.argsort(scores)[::-1][:top_k]
        return [
            SessionHit(
                document_id=owners[i][0].id,
                document_name=owners[i][0].name,
                page=owners[i][1].page,
                text=owners[i][1].text,
                score=float(scores[i]),
            )
            for i in best
        ]


store = SessionStore()
