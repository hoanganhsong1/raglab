# RAGLab Architecture

This document explains the core design so contributors can extend the framework
without breaking its guarantees: **modularity, reproducibility, and research
friendliness.**

## The contract lives in `raglab.core`

`raglab.core` defines the *vocabulary* and the *interfaces*. Every other
subpackage depends on `core`; `core` depends on nothing but `numpy`. This
one-directional dependency is what prevents circular imports and lets any single
stage be replaced in isolation.

### Data types (`core/types.py`)

Immutable, frozen dataclasses that flow between stages:

| Type | Produced by | Meaning |
| --- | --- | --- |
| `Document` | Loader | Raw parsed source text + provenance |
| `Chunk` | Chunker | A retrievable span (optionally embedded) |
| `Query` | caller | A user question (optionally embedded) |
| `ScoredChunk` | Retriever / Reranker | A chunk + relevance score |
| `GenerationResult` | Generator | Answer + supporting context + prompt |
| `ExperimentRecord` | Pipeline | Reproducibility record for one run |

Immutability is deliberate: a stage never mutates its input, it returns new
values (`chunk.with_embedding(v)`, `query.with_text(rewrite)`). This removes
hidden side-effects and keeps experiments deterministic.

### Interfaces (`core/interfaces.py`)

Each stage is an ABC with a single responsibility:

- `Loader.load(source) -> [Document]`
- `Chunker.chunk(documents) -> [Chunk]`
- `EmbeddingModel.embed(texts) / embed_query(text)` — plus `dimension`, `name`
- `VectorStore.add(chunks)` / `search(embedding, top_k) -> [ScoredChunk]`
- `Retriever.retrieve(query, top_k) -> [ScoredChunk]`
- `Reranker.rerank(query, chunks, top_k) -> [ScoredChunk]`
- `Generator.generate(query, contexts) -> GenerationResult`
- `Evaluator.evaluate(...) -> {metric: value}`

A concrete backend subclasses exactly one interface and lives in its own module.
Nothing subclasses across stages, so swapping FAISS for Qdrant, or fixed
chunking for semantic chunking, touches one file.

**Why ABCs over `Protocol`?** ABCs give a discoverable, documented, runtime-
enforced contract and a home for shared convenience methods
(`EmbeddingModel.embed_chunks`, `Loader.load_many`). Dependency injection is
still the rule — the pipeline receives constructed instances.

### Retriever vs. VectorStore

These are separate on purpose. The `VectorStore` only does vector I/O and
nearest-neighbour search. The `Retriever` decides *strategy* — pure dense (uses
one store), MMR (re-scores store results for diversity), or hybrid (fuses a
dense store with a sparse BM25 index). Keeping them apart is what makes
"does hybrid beat dense?" a one-line component swap.

## The pipeline (`core/pipeline.py`)

`RAGPipeline` is a thin orchestrator. It:

1. **Indexes**: `Loader → Chunker → EmbeddingModel → VectorStore`.
2. **Queries**: embeds the query, calls the `Retriever`, optionally the
   `Reranker`, then the `Generator`.
3. **Records** an `ExperimentRecord` per query (components, params, per-stage
   latency, token usage, git commit) into `pipeline.history`.

It owns no retrieval logic itself — all intelligence is in the injected
components, all behaviour knobs are in `PipelineConfig`.

## Configuration & registry

- `PipelineConfig` (`core/config.py`) holds runtime knobs (`retrieve_top_k`,
  `rerank_top_k`, `prompt_template`) and validates invariants early. Config is
  data, kept separate from component construction so runs are describable and
  sweepable.
- `registry` (`core/registry.py`) maps `(stage, name) -> factory` so a pipeline
  can be built from a config file (`chunker: semantic`, `retriever: hybrid`)
  without hard-coded imports at the call site.

## Extending: checklist

1. Subclass the right interface.
2. Place it in the matching module directory.
3. `@register("<stage>", "<name>")` it.
4. Unit-test it; add an integration path if it changes retrieval behaviour.
5. Document purpose, I/O, an example, the **research question** it answers, and
   paper references.
6. Add a benchmark so its effect on Recall@k / nDCG / faithfulness / latency /
   cost is measurable.

## Reproducibility guarantees

- Frozen data types → deterministic stage outputs.
- `ExperimentRecord` per run → full configuration + measurements + git commit.
- Config-as-data + registry → runs reconstructable from a serialized config.
