# RAGLab

A modular, research-grade **Retrieval-Augmented Generation** framework built
from scratch — an experimental platform for studying RAG, implementing
state-of-the-art techniques, and running reproducible benchmarks.

This is **not** an application and **not** a LangChain clone. It is a research
framework where every stage of the pipeline is an independent, replaceable
component programmed against a small set of abstract interfaces.

## Status

Scaffold + core interfaces are in place and smoke-tested. Concrete backends
(loaders, chunkers, embedders, vector stores, retrievers, rerankers, generators,
evaluators) are stubs to be implemented module by module.

## Design in one picture

```
Loader → Chunker → EmbeddingModel → VectorStore → Retriever → [Reranker] → Generator
                                                                    Evaluator (offline)
```

Every arrow crosses an interface boundary defined in
[`raglab/core/interfaces.py`](raglab/core/interfaces.py). Components are wired by
**dependency injection** through [`RAGPipeline`](raglab/core/pipeline.py); the
pipeline itself contains no retrieval logic, only orchestration and experiment
logging.

## Layout

```
raglab/
  core/        types, interfaces, config, registry, pipeline   <- the contract
  loader/      pdf / txt / markdown loaders
  chunker/     fixed / recursive / semantic
  embedding/   openai / bge / e5
  vectordb/    faiss / chroma / qdrant
  retriever/   similarity / mmr / hybrid
  reranker/    bge / cross-encoder
  generator/   openai / llama
  evaluation/  recall / precision / mrr / ndcg / faithfulness
  benchmark/   benchmark_runner
tests/         unit + integration (see test_pipeline_smoke.py)
examples/      runnable benchmark examples
docs/          per-module design docs
datasets/      dataset manifests (raw data git-ignored)
```

## Quickstart

```bash
pip install -e ".[dev]"          # core + dev tools (numpy only for core)
pip install -e ".[faiss,hf]"     # add backends as needed
pytest
```

Minimal usage — see [`tests/test_pipeline_smoke.py`](tests/test_pipeline_smoke.py)
for a complete in-memory implementation of every interface:

```python
from raglab.core import RAGPipeline, PipelineConfig

pipeline = RAGPipeline(
    loader=my_loader,
    chunker=my_chunker,
    embedding=my_embedder,
    vector_store=my_store,
    retriever=my_retriever,
    reranker=my_reranker,        # optional
    generator=my_generator,
    config=PipelineConfig(retrieve_top_k=10, rerank_top_k=5),
)
pipeline.index(["docs/paper.pdf"])
result = pipeline.query("What is retrieval-augmented generation?")
print(result.answer)
print(pipeline.history[-1])       # reproducibility record for the run
```

## Adding a component

1. Subclass the relevant interface in `raglab/core/interfaces.py`.
2. Put it in the matching module directory (e.g. `chunker/semantic_chunker.py`).
3. Register it: `@register("chunker", "semantic")` for config-driven builds.
4. Add unit tests and a `docs/` entry (purpose, I/O, references, research
   question it answers).

## Research principles

Every feature must answer at least one research question (e.g. *"does semantic
chunking improve Recall@10?"*) and be evaluable via the metrics in
`raglab/evaluation/`. Each `pipeline.query(...)` records an `ExperimentRecord`
(components, params, latency, cost, git commit) so runs are reproducible.
