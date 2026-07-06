"""The RAG pipeline: orchestrates injected components end to end.

The pipeline is intentionally *thin*. It owns no retrieval logic of its own; it
simply sequences the injected components and records what happened. All
intelligence lives in the components, all wiring is dependency injection, and
all behaviour knobs live in :class:`~raglab.core.config.PipelineConfig`. This is
what keeps stages independently replaceable.

Two phases:
    * :meth:`index` — Loader → Chunker → EmbeddingModel → VectorStore.
    * :meth:`query` — EmbeddingModel(query) → Retriever → [Reranker] → Generator.

Every :meth:`query` call returns a :class:`GenerationResult` and appends an
:class:`ExperimentRecord` (with latency + component descriptions) to
:attr:`history`, giving reproducibility for free.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Iterable

from raglab.core.config import PipelineConfig
from raglab.core.interfaces import (
    Chunker,
    EmbeddingModel,
    Generator,
    Loader,
    Reranker,
    Retriever,
    VectorStore,
)
from raglab.core.types import Chunk, Document, ExperimentRecord, GenerationResult, Query

__all__ = ["RAGPipeline"]


def _git_commit() -> str | None:
    """Best-effort current git commit hash (for experiment tracking)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        return out.stdout.strip() or None
    except Exception:  # pragma: no cover - git may be absent
        return None


class RAGPipeline:
    """Compose injected components into a runnable RAG system.

    Args:
        embedding: Model used for both documents (indexing) and queries.
        vector_store: Where chunk embeddings are indexed and searched.
        retriever: Turns a query into candidate chunks. Note the retriever is
            what actually *uses* the vector store / sparse index; the pipeline
            passes the query to it and stays agnostic to the strategy.
        generator: Produces the final answer.
        loader: Optional — required only if you call :meth:`index` with sources.
        chunker: Optional — required only if you call :meth:`index`.
        reranker: Optional — when present and enabled in config, reorders
            candidates before generation.
        config: Runtime knobs (top-k, prompt template, …).
        dataset: Optional dataset label recorded in experiment history.

    All components are provided pre-constructed (dependency injection). The
    pipeline never imports a concrete backend.
    """

    def __init__(
        self,
        *,
        embedding: EmbeddingModel,
        vector_store: VectorStore,
        retriever: Retriever,
        generator: Generator,
        loader: Loader | None = None,
        chunker: Chunker | None = None,
        reranker: Reranker | None = None,
        config: PipelineConfig | None = None,
        dataset: str = "unspecified",
    ) -> None:
        self.embedding = embedding
        self.vector_store = vector_store
        self.retriever = retriever
        self.generator = generator
        self.loader = loader
        self.chunker = chunker
        self.reranker = reranker
        self.config = config or PipelineConfig()
        self.dataset = dataset
        self.history: list[ExperimentRecord] = []

    # ------------------------------------------------------------------ index
    def index(self, sources: Iterable[str]) -> list[Chunk]:
        """Load, chunk, embed, and index the given sources.

        Requires a ``loader`` and ``chunker`` to have been injected.

        Returns:
            The list of embedded chunks that were added to the vector store.
        """
        if self.loader is None or self.chunker is None:
            raise RuntimeError(
                "index() requires both a loader and a chunker to be provided."
            )
        documents = self.loader.load_many(sources)
        return self.index_documents(documents)

    def index_documents(self, documents: list[Document]) -> list[Chunk]:
        """Chunk, embed, and index already-loaded documents.

        Split out from :meth:`index` so callers who already have Documents (e.g.
        a benchmark dataset) can skip the loader.
        """
        if self.chunker is None:
            raise RuntimeError("index_documents() requires a chunker to be provided.")
        chunks = self.chunker.chunk(documents)
        embedded = self.embedding.embed_chunks(chunks)
        self.vector_store.add(embedded)
        return embedded

    # ------------------------------------------------------------------ query
    def query(self, question: str | Query) -> GenerationResult:
        """Run retrieval (+ optional reranking) and generate an answer.

        A per-call :class:`ExperimentRecord` is appended to :attr:`history`
        capturing components, params, and latency.
        """
        query = question if isinstance(question, Query) else Query(text=question)
        if query.embedding is None:
            query = query.with_embedding(self.embedding.embed_query(query.text))

        t0 = time.perf_counter()

        candidates = self.retriever.retrieve(query, top_k=self.config.retrieve_top_k)
        t_retrieved = time.perf_counter()

        contexts = candidates
        used_reranker = False
        if self.reranker is not None and self.config.use_reranker:
            contexts = self.reranker.rerank(
                query, candidates, top_k=self.config.rerank_top_k
            )
            used_reranker = True
        else:
            contexts = candidates[: self.config.rerank_top_k]
        t_reranked = time.perf_counter()

        result = self.generator.generate(query, contexts)
        t_generated = time.perf_counter()

        if not self.config.include_scores_in_result:
            result = GenerationResult(
                answer=result.answer,
                query=result.query,
                contexts=(),
                prompt=result.prompt,
                model=result.model,
                usage=result.usage,
                metadata=result.metadata,
            )

        self._record(
            query=query,
            used_reranker=used_reranker,
            latencies_ms={
                "retrieval_ms": (t_retrieved - t0) * 1e3,
                "rerank_ms": (t_reranked - t_retrieved) * 1e3,
                "generation_ms": (t_generated - t_reranked) * 1e3,
                "total_ms": (t_generated - t0) * 1e3,
            },
            usage=dict(result.usage),
        )
        return result

    # ----------------------------------------------------------------- record
    def _record(
        self,
        *,
        query: Query,
        used_reranker: bool,
        latencies_ms: dict[str, float],
        usage: dict[str, float],
    ) -> None:
        """Append an :class:`ExperimentRecord` describing this query run."""
        components = {
            "embedding": getattr(self.embedding, "name", type(self.embedding).__name__),
            "vector_store": type(self.vector_store).__name__,
            "retriever": type(self.retriever).__name__,
            "generator": type(self.generator).__name__,
        }
        if self.chunker is not None:
            components["chunker"] = type(self.chunker).__name__
        if used_reranker and self.reranker is not None:
            components["reranker"] = type(self.reranker).__name__

        self.history.append(
            ExperimentRecord(
                dataset=self.dataset,
                components=components,
                params={
                    "query_id": query.id,
                    "retrieve_top_k": self.config.retrieve_top_k,
                    "rerank_top_k": self.config.rerank_top_k,
                    "use_reranker": used_reranker,
                    "indexed_chunks": len(self.vector_store),
                },
                metrics={**latencies_ms, **usage},
                git_commit=_git_commit(),
            )
        )
