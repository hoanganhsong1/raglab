"""RAGLab — a modular, research-grade Retrieval-Augmented Generation framework.

RAGLab is organized so that every stage of a RAG pipeline is an independent,
replaceable component that programs against a small set of abstract interfaces
(see :mod:`raglab.core.interfaces`). This makes it easy to swap a single stage
(e.g. a chunker or a retriever), run controlled experiments, and reproduce
benchmarks.

Typical usage::

    from raglab.core import RAGPipeline, PipelineConfig

    pipeline = RAGPipeline(
        loader=...,
        chunker=...,
        embedding=...,
        vector_store=...,
        retriever=...,
        reranker=...,   # optional
        generator=...,
    )
    pipeline.index(["docs/paper.pdf"])
    result = pipeline.query("What is retrieval-augmented generation?")
    print(result.answer)
"""

from raglab.core import (  # noqa: F401
    Chunk,
    Document,
    GenerationResult,
    PipelineConfig,
    Query,
    RAGPipeline,
    ScoredChunk,
)

__version__ = "0.0.1"

__all__ = [
    "Chunk",
    "Document",
    "GenerationResult",
    "PipelineConfig",
    "Query",
    "RAGPipeline",
    "ScoredChunk",
    "__version__",
]
