"""Core data types shared by every RAGLab component.

These types form the *vocabulary* of the framework: they are the values that
flow between stages of the pipeline (loader → chunker → embedding → vector store
→ retriever → reranker → generator → evaluation). Keeping them small, immutable,
and dependency-free is what lets components stay loosely coupled.

Design decisions
----------------
* **Immutability.** Every type is a frozen dataclass. A stage never mutates its
  input; it returns new values. This eliminates a whole class of hidden
  side-effects and makes experiments deterministic and easy to reason about.
* **Embeddings as ``numpy`` arrays.** Vectors are ``np.ndarray`` (float32 by
  convention) rather than ``list[float]`` so that vector stores and similarity
  math stay fast, while the *interfaces* remain backend-agnostic.
* **Free-form metadata.** Each type carries a ``metadata`` mapping so that
  research features (metadata filtering, provenance, multi-hop hop counts, …)
  can attach information without changing the type signatures.

Inputs / outputs
----------------
* :class:`Document` — a raw unit produced by a loader.
* :class:`Chunk` — a retrievable span produced by a chunker.
* :class:`Query` — a user question (optionally with an embedding).
* :class:`ScoredChunk` — a chunk plus a relevance score, produced by
  retrievers/rerankers.
* :class:`GenerationResult` — the final answer plus its supporting context.
* :class:`ExperimentRecord` — a reproducibility record for one pipeline run.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Mapping

import numpy as np

# A dense embedding vector. float32 by convention across the framework.
Vector = np.ndarray

Metadata = Mapping[str, Any]

__all__ = [
    "Vector",
    "Metadata",
    "Document",
    "Chunk",
    "Query",
    "ScoredChunk",
    "GenerationResult",
    "ExperimentRecord",
    "new_id",
]


def new_id() -> str:
    """Return a fresh, collision-resistant identifier."""
    return uuid.uuid4().hex


@dataclass(frozen=True, slots=True)
class Document:
    """A raw document produced by a :class:`~raglab.core.interfaces.Loader`.

    Attributes:
        content: The document's full text.
        id: Stable identifier (defaults to a random uuid).
        source: Where the document came from (path, URL, dataset id, …).
        metadata: Arbitrary provenance / attributes (title, page count, …).
    """

    content: str
    id: str = field(default_factory=new_id)
    source: str | None = None
    metadata: Metadata = field(default_factory=dict)

    def with_metadata(self, **extra: Any) -> "Document":
        """Return a copy with ``extra`` merged into ``metadata``."""
        return replace(self, metadata={**self.metadata, **extra})


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable span of a document, produced by a chunker.

    A chunk is the atomic unit that gets embedded, indexed, and retrieved.

    Attributes:
        content: The chunk text.
        doc_id: Id of the parent :class:`Document`.
        id: Stable identifier for this chunk.
        start: Character offset of the chunk within the parent document.
        end: End character offset (exclusive) within the parent document.
        embedding: Optional dense vector (filled in by an EmbeddingModel).
        metadata: Arbitrary attributes (section, page, parent-chunk id, …).
    """

    content: str
    doc_id: str
    id: str = field(default_factory=new_id)
    start: int | None = None
    end: int | None = None
    embedding: Vector | None = None
    metadata: Metadata = field(default_factory=dict)

    def with_embedding(self, embedding: Vector) -> "Chunk":
        """Return a copy of this chunk carrying ``embedding``."""
        return replace(self, embedding=np.asarray(embedding, dtype=np.float32))

    def with_metadata(self, **extra: Any) -> "Chunk":
        """Return a copy with ``extra`` merged into ``metadata``."""
        return replace(self, metadata={**self.metadata, **extra})


@dataclass(frozen=True, slots=True)
class Query:
    """A user query flowing into the retrieval + generation stages.

    Attributes:
        text: The natural-language question.
        id: Stable identifier for the query.
        embedding: Optional dense vector for the query.
        metadata: Arbitrary attributes (filters, rewrite history, hop, …).
    """

    text: str
    id: str = field(default_factory=new_id)
    embedding: Vector | None = None
    metadata: Metadata = field(default_factory=dict)

    def with_embedding(self, embedding: Vector) -> "Query":
        """Return a copy of this query carrying ``embedding``."""
        return replace(self, embedding=np.asarray(embedding, dtype=np.float32))

    def with_text(self, text: str) -> "Query":
        """Return a copy with rewritten ``text`` (keeps id + metadata).

        Useful for query-rewriting / HyDE / multi-query experiments where the
        original query id must be preserved for evaluation.
        """
        return replace(self, text=text, embedding=None)


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A chunk paired with a relevance score.

    Produced by retrievers and rerankers. Higher ``score`` means more relevant;
    the exact scale depends on the component (cosine similarity, BM25, a
    cross-encoder logit, …), so scores are only comparable *within* one ranking.

    Attributes:
        chunk: The retrieved chunk.
        score: Relevance score (higher = more relevant).
        rank: Optional 0-based position in the ranking it came from.
        source: Optional label of the component that produced the score
            (e.g. ``"bm25"``, ``"dense"``, ``"bge-reranker"``).
    """

    chunk: Chunk
    score: float
    rank: int | None = None
    source: str | None = None

    def with_score(self, score: float, source: str | None = None) -> "ScoredChunk":
        """Return a copy with a new score (e.g. after reranking)."""
        return replace(self, score=score, source=source or self.source)


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """The final output of a RAG pipeline for one query.

    Attributes:
        answer: The generated answer text.
        query: The originating query.
        contexts: The chunks passed to the generator, in prompt order.
        prompt: The exact prompt sent to the generator (for reproducibility).
        model: Name/id of the generator model used.
        usage: Token / cost accounting (``prompt_tokens``, ``completion_tokens``,
            ``cost_usd``, …).
        metadata: Anything else worth recording (latency, temperature, …).
    """

    answer: str
    query: Query
    contexts: tuple[ScoredChunk, ...] = ()
    prompt: str | None = None
    model: str | None = None
    usage: Mapping[str, float] = field(default_factory=dict)
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """A reproducibility record describing a single pipeline run.

    This captures the full configuration + measurements required by the
    project's experiment-tracking guidelines, so runs can be compared and
    reproduced.

    Attributes:
        dataset: Dataset name / id.
        components: Mapping of stage → component description
            (e.g. ``{"embedding": "bge-base-en-v1.5", "retriever": "mmr"}``).
        params: Hyper-parameters (``top_k``, ``chunk_size``, ``lambda``, …).
        metrics: Measured metrics (``recall@10``, ``ndcg@10``, ``latency_ms``…).
        git_commit: Git commit hash of the code that produced the run.
        timestamp: UTC timestamp when the run was recorded.
        notes: Optional free-text notes.
    """

    dataset: str
    components: Mapping[str, str] = field(default_factory=dict)
    params: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)
    git_commit: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str | None = None
