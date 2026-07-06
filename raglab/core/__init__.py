"""RAGLab core: shared types, abstract interfaces, config, registry, pipeline.

This subpackage defines *the contract* of the framework. Concrete backends live
in sibling subpackages (``raglab.loader``, ``raglab.embedding``, …) and depend
only on what is exported here — never the other way around.
"""

from raglab.core.config import PipelineConfig
from raglab.core.interfaces import (
    Chunker,
    EmbeddingModel,
    Evaluator,
    Generator,
    Loader,
    Reranker,
    Retriever,
    VectorStore,
    cosine_similarity,
)
from raglab.core.pipeline import RAGPipeline
from raglab.core.registry import available, build, register
from raglab.core.types import (
    Chunk,
    Document,
    ExperimentRecord,
    GenerationResult,
    Query,
    ScoredChunk,
    Vector,
    new_id,
)

__all__ = [
    # types
    "Chunk",
    "Document",
    "ExperimentRecord",
    "GenerationResult",
    "Query",
    "ScoredChunk",
    "Vector",
    "new_id",
    # interfaces
    "Chunker",
    "EmbeddingModel",
    "Evaluator",
    "Generator",
    "Loader",
    "Reranker",
    "Retriever",
    "VectorStore",
    "cosine_similarity",
    # config / registry / pipeline
    "PipelineConfig",
    "RAGPipeline",
    "register",
    "build",
    "available",
]
