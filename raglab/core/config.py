"""Declarative configuration for pipelines and experiments.

Configuration is kept *separate* from the components themselves so that a run
can be fully described by data (which is what makes experiments reproducible and
sweepable). A :class:`PipelineConfig` holds the knobs that the pipeline reads at
runtime (top-k values, whether to rerank, prompt template); it does **not**
construct components — that is dependency injection's job, wired either by hand
or by :mod:`raglab.core.registry`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["PipelineConfig"]


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Runtime knobs for a :class:`~raglab.core.pipeline.RAGPipeline`.

    Attributes:
        retrieve_top_k: How many candidates the retriever returns.
        rerank_top_k: How many chunks survive reranking and reach the generator.
            Ignored when no reranker is attached.
        use_reranker: Whether to run the reranker stage (if one is provided).
        prompt_template: Template with ``{context}`` and ``{question}`` fields
            used to build the generator prompt. ``None`` lets the generator use
            its own default.
        include_scores_in_result: Whether to attach the reranked/retrieved
            contexts to the :class:`GenerationResult`.
        extra: Escape hatch for component-specific settings (recorded in the
            experiment log but not interpreted by the pipeline).
    """

    retrieve_top_k: int = 10
    rerank_top_k: int = 5
    use_reranker: bool = True
    prompt_template: str | None = None
    include_scores_in_result: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate invariants early so misconfigured runs fail fast."""
        if self.retrieve_top_k <= 0:
            raise ValueError("retrieve_top_k must be positive")
        if self.rerank_top_k <= 0:
            raise ValueError("rerank_top_k must be positive")
        if self.rerank_top_k > self.retrieve_top_k:
            raise ValueError("rerank_top_k cannot exceed retrieve_top_k")

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict (for experiment records / logging)."""
        return asdict(self)
