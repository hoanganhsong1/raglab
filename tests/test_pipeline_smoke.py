"""End-to-end smoke test using in-memory fakes for every interface.

This test doubles as the canonical example of how to implement each core
interface. It uses no external services or heavy models: a hashing embedder, a
brute-force in-memory vector store, a similarity retriever, and an
extractive "generator". If this passes, the contracts in
``raglab.core.interfaces`` compose correctly through ``RAGPipeline``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from raglab.core import (
    Chunk,
    Chunker,
    Document,
    EmbeddingModel,
    GenerationResult,
    Generator,
    Loader,
    PipelineConfig,
    Query,
    RAGPipeline,
    Retriever,
    ScoredChunk,
    Vector,
    VectorStore,
    cosine_similarity,
)


# --------------------------------------------------------------------------- fakes
class ListLoader(Loader):
    """Loader that treats each source string as raw document text."""

    def load(self, source: str) -> list[Document]:
        return [Document(content=source, source="inline")]


class SentenceChunker(Chunker):
    """Trivial chunker: one chunk per '. '-delimited sentence."""

    def chunk(self, documents: Sequence[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            for part in filter(None, (p.strip() for p in doc.content.split("."))):
                chunks.append(Chunk(content=part, doc_id=doc.id))
        return chunks


class HashingEmbedding(EmbeddingModel):
    """Deterministic bag-of-words hashing embedder (no model download)."""

    name = "hashing-8"

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> Vector:
        vec = np.zeros(self._dim, dtype=np.float32)
        for token in text.lower().split():
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self._dim] += 1.0
        return vec

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed_one(t) for t in texts]


class InMemoryStore(VectorStore):
    """Brute-force cosine vector store — the reference VectorStore."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def add(self, chunks: Sequence[Chunk]) -> None:
        self._chunks.extend(chunks)

    def search(self, embedding: Vector, top_k: int) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(chunk=c, score=cosine_similarity(embedding, c.embedding), source="dense")
            for c in self._chunks
            if c.embedding is not None
        ]
        scored.sort(key=lambda s: s.score, reverse=True)
        return [
            ScoredChunk(chunk=s.chunk, score=s.score, rank=i, source=s.source)
            for i, s in enumerate(scored[:top_k])
        ]

    def __len__(self) -> int:
        return len(self._chunks)


class SimilarityRetriever(Retriever):
    """Dense retriever delegating to a VectorStore."""

    def __init__(self, store: VectorStore) -> None:
        self.store = store

    def retrieve(self, query: Query, top_k: int) -> list[ScoredChunk]:
        assert query.embedding is not None, "pipeline embeds the query first"
        return self.store.search(query.embedding, top_k)


class ExtractiveGenerator(Generator):
    """'Generator' that echoes the top context — enough to test wiring."""

    def generate(self, query: Query, contexts: Sequence[ScoredChunk]) -> GenerationResult:
        top = contexts[0].chunk.content if contexts else ""
        prompt = f"Q: {query.text}\nContext: {top}"
        return GenerationResult(
            answer=top,
            query=query,
            contexts=tuple(contexts),
            prompt=prompt,
            model="extractive-fake",
            usage={"prompt_tokens": float(len(prompt.split()))},
        )


# --------------------------------------------------------------------------- tests
def _build_pipeline() -> RAGPipeline:
    store = InMemoryStore()
    return RAGPipeline(
        loader=ListLoader(),
        chunker=SentenceChunker(),
        embedding=HashingEmbedding(),
        vector_store=store,
        retriever=SimilarityRetriever(store),
        generator=ExtractiveGenerator(),
        reranker=None,
        config=PipelineConfig(retrieve_top_k=3, rerank_top_k=2, use_reranker=False),
        dataset="smoke",
    )


def test_index_and_query_end_to_end() -> None:
    pipe = _build_pipeline()
    pipe.index(
        [
            "Retrieval augmented generation grounds answers in documents. "
            "Cats are small domestic animals. "
            "Dense retrieval uses vector similarity to find relevant chunks."
        ]
    )
    assert len(pipe.vector_store) == 3

    result = pipe.query("How does dense retrieval work?")
    assert "retrieval" in result.answer.lower()
    assert result.model == "extractive-fake"
    assert len(result.contexts) == 2  # truncated to rerank_top_k


def test_experiment_history_is_recorded() -> None:
    pipe = _build_pipeline()
    pipe.index(["Hybrid search combines dense and sparse retrieval methods."])
    pipe.query("What is hybrid search?")

    assert len(pipe.history) == 1
    record = pipe.history[0]
    assert record.dataset == "smoke"
    assert record.components["embedding"] == "hashing-8"
    assert "total_ms" in record.metrics
    assert record.params["retrieve_top_k"] == 3


def test_config_validates_topk_invariants() -> None:
    import pytest

    with pytest.raises(ValueError):
        PipelineConfig(retrieve_top_k=2, rerank_top_k=5)
