"""Abstract interfaces for every replaceable RAGLab component.

This module is the heart of the framework's design principle: **program against
interfaces, never against implementations.** Each stage of a RAG pipeline is
defined here as an abstract base class (ABC) with a single responsibility. A
concrete backend (FAISS, OpenAI, BGE, BM25, …) lives in its own module and
subclasses exactly one of these interfaces, so any stage can be swapped without
touching the rest of the system.

Why ABCs (and not bare ``typing.Protocol``)?
    ABCs give us (a) a discoverable, documented contract, (b) runtime enforcement
    that subclasses implement the required methods, and (c) a natural place to
    hang shared convenience methods (e.g. ``EmbeddingModel.embed_query``
    defaulting to ``embed`` of a single text). Dependency injection is still the
    rule — the pipeline receives already-constructed instances.

The pipeline (``core.pipeline``) wires these together::

    Loader → Chunker → EmbeddingModel → VectorStore → Retriever
           → [Reranker] → Generator          Evaluator (offline)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from raglab.core.types import (
    Chunk,
    Document,
    GenerationResult,
    Query,
    ScoredChunk,
    Vector,
)

__all__ = [
    "Loader",
    "Chunker",
    "EmbeddingModel",
    "VectorStore",
    "Retriever",
    "Reranker",
    "Generator",
    "Evaluator",
]


class Loader(ABC):
    """Turn a raw source into :class:`Document` objects.

    Single responsibility: I/O and parsing only — no chunking, no cleaning
    beyond what is needed to produce usable text.

    Implementations: ``loader/pdf_loader.py``, ``loader/txt_loader.py``,
    ``loader/markdown_loader.py``.
    """

    @abstractmethod
    def load(self, source: str) -> list[Document]:
        """Load a single source (path, URL, id) into one or more documents."""

    def load_many(self, sources: Iterable[str]) -> list[Document]:
        """Load several sources. Override if a backend can batch efficiently."""
        docs: list[Document] = []
        for src in sources:
            docs.extend(self.load(src))
        return docs


class Chunker(ABC):
    """Split documents into retrievable :class:`Chunk` spans.

    Single responsibility: segmentation strategy only. This is where research
    questions like *"does semantic chunking improve Recall@10?"* are answered.

    Implementations: ``chunker/fixed_chunker.py``,
    ``chunker/recursive_chunker.py``, ``chunker/semantic_chunker.py``.
    """

    @abstractmethod
    def chunk(self, documents: Sequence[Document]) -> list[Chunk]:
        """Segment ``documents`` into chunks (order is preserved per document)."""


class EmbeddingModel(ABC):
    """Map text to dense vectors.

    Single responsibility: text → vector. Implementations must expose the
    embedding ``dimension`` and a human-readable ``name`` so that runs are
    self-describing for experiment tracking.

    Implementations: ``embedding/openai_embedding.py``,
    ``embedding/bge_embedding.py``, ``embedding/e5_embedding.py``.
    """

    #: Human-readable model identifier, e.g. ``"BAAI/bge-base-en-v1.5"``.
    name: str

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the produced vectors."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Embed a batch of texts (documents). Returns one vector per text."""

    def embed_query(self, text: str) -> Vector:
        """Embed a single query.

        Separated from :meth:`embed` because some models (E5, BGE, …) use a
        different instruction/prefix for queries vs. documents. The default
        simply reuses :meth:`embed`; asymmetric models should override.
        """
        return self.embed([text])[0]

    def embed_chunks(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Attach embeddings to ``chunks`` (convenience over :meth:`embed`)."""
        vectors = self.embed([c.content for c in chunks])
        return [c.with_embedding(v) for c, v in zip(chunks, vectors, strict=True)]


class VectorStore(ABC):
    """Persist chunk embeddings and answer nearest-neighbour queries.

    Single responsibility: indexing + vector search. The store owns the chunks
    it has been given and can return them by id.

    Implementations: ``vectordb/faiss_store.py``, ``vectordb/chroma_store.py``,
    ``vectordb/qdrant_store.py``.
    """

    @abstractmethod
    def add(self, chunks: Sequence[Chunk]) -> None:
        """Index ``chunks``. Each chunk is expected to carry an ``embedding``."""

    @abstractmethod
    def search(self, embedding: Vector, top_k: int) -> list[ScoredChunk]:
        """Return the ``top_k`` chunks most similar to ``embedding``."""

    @abstractmethod
    def __len__(self) -> int:
        """Number of chunks currently indexed."""

    def persist(self, path: str) -> None:  # pragma: no cover - optional capability
        """Persist the index to ``path``. Optional; override if supported."""
        raise NotImplementedError(f"{type(self).__name__} does not support persist()")

    def load(self, path: str) -> None:  # pragma: no cover - optional capability
        """Load a previously persisted index from ``path``. Optional."""
        raise NotImplementedError(f"{type(self).__name__} does not support load()")


class Retriever(ABC):
    """Select candidate chunks for a query.

    Single responsibility: turn a :class:`Query` into a ranked list of
    :class:`ScoredChunk`. A retriever may use a :class:`VectorStore` (dense), a
    sparse index (BM25), or combine several (hybrid). This is where research
    questions like *"does hybrid search beat dense retrieval?"* are answered.

    Implementations: ``retriever/similarity.py``, ``retriever/mmr.py``,
    ``retriever/hybrid.py``.
    """

    @abstractmethod
    def retrieve(self, query: Query, top_k: int) -> list[ScoredChunk]:
        """Return up to ``top_k`` scored chunks for ``query`` (best first)."""


class Reranker(ABC):
    """Reorder retrieved candidates with a stronger relevance model.

    Single responsibility: given a query and a candidate set, produce a better
    ordering (typically with a cross-encoder). Answers *"does reranking improve
    precision?"*.

    Implementations: ``reranker/bge_reranker.py``,
    ``reranker/cross_encoder.py``.
    """

    @abstractmethod
    def rerank(
        self, query: Query, chunks: Sequence[ScoredChunk], top_k: int | None = None
    ) -> list[ScoredChunk]:
        """Return ``chunks`` reordered by relevance, truncated to ``top_k``."""


class Generator(ABC):
    """Produce an answer conditioned on retrieved context.

    Single responsibility: (query, contexts) → answer. Prompt construction may
    live here or in an injected prompt template; either way the exact prompt is
    recorded on the :class:`GenerationResult` for reproducibility.

    Implementations: ``generator/openai_generator.py``,
    ``generator/llama_generator.py``.
    """

    @abstractmethod
    def generate(self, query: Query, contexts: Sequence[ScoredChunk]) -> GenerationResult:
        """Generate an answer for ``query`` grounded in ``contexts``."""


class Evaluator(ABC):
    """Score pipeline outputs against ground truth (offline).

    Single responsibility: compute one or more metrics for a batch of
    predictions. Retrieval metrics (Recall@k, nDCG, MRR) compare retrieved chunk
    ids to relevant ids; generation metrics (faithfulness, answer relevancy)
    compare answers to references/context.

    Implementations: ``evaluation/recall.py``, ``evaluation/ndcg.py``,
    ``evaluation/mrr.py``, ``evaluation/faithfulness.py``.
    """

    #: Metric name(s) this evaluator reports, e.g. ``["recall@10"]``.
    name: str

    @abstractmethod
    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Return a mapping of metric name → value.

        Signature is intentionally loose: retrieval evaluators take
        (retrieved, relevant); generation evaluators take (answer, reference,
        contexts). Concrete subclasses narrow this with precise type hints.
        """


def cosine_similarity(a: Vector, b: Vector) -> float:
    """Cosine similarity between two vectors — a shared helper for retrievers.

    Kept here (rather than in a util grab-bag) because similarity is core to the
    retrieval contract and several stores/retrievers need an identical, tested
    implementation.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)
