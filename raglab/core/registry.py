"""A tiny component registry for building pipelines from configuration.

The registry maps a *name* (e.g. ``"fixed"``, ``"faiss"``, ``"bge"``) to a
factory for a component that implements one of the core interfaces. This is what
lets an experiment be described entirely by data — a YAML/JSON config naming
``chunker: recursive`` and ``retriever: hybrid`` — and then materialised without
hard-coding imports at the call site.

It is deliberately minimal (no plugin auto-discovery magic): components register
themselves with a decorator, and :func:`build` looks them up. This keeps the
control flow explicit and debuggable, in line with the project's "avoid
unnecessary abstractions" philosophy.

Example::

    from raglab.core.registry import register, build
    from raglab.core.interfaces import Chunker

    @register("chunker", "fixed")
    class FixedChunker(Chunker):
        def __init__(self, chunk_size: int = 512): ...
        def chunk(self, documents): ...

    chunker = build("chunker", "fixed", chunk_size=256)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

__all__ = ["register", "build", "available", "clear"]

T = TypeVar("T")

# stage -> {name -> factory}
_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {}


def register(stage: str, name: str) -> Callable[[type[T]], type[T]]:
    """Class decorator registering a component under ``stage``/``name``.

    Args:
        stage: The interface family, e.g. ``"chunker"``, ``"retriever"``.
        name: The unique key for this implementation within the stage.

    Raises:
        ValueError: If ``name`` is already registered for ``stage``.
    """

    def _decorator(cls: type[T]) -> type[T]:
        bucket = _REGISTRY.setdefault(stage, {})
        if name in bucket:
            raise ValueError(f"'{name}' is already registered for stage '{stage}'")
        bucket[name] = cls
        return cls

    return _decorator


def build(stage: str, name: str, /, **kwargs: Any) -> Any:
    """Instantiate the component registered under ``stage``/``name``.

    Args:
        stage: The interface family.
        name: The implementation key.
        **kwargs: Constructor arguments passed straight to the factory.

    Raises:
        KeyError: If nothing is registered under ``stage``/``name``.
    """
    try:
        factory = _REGISTRY[stage][name]
    except KeyError as exc:
        known = available(stage)
        raise KeyError(
            f"No component '{name}' registered for stage '{stage}'. Known: {known}"
        ) from exc
    return factory(**kwargs)


def available(stage: str | None = None) -> dict[str, list[str]] | list[str]:
    """List registered component names.

    Args:
        stage: If given, return the names for that stage only; otherwise return
            a mapping of every stage to its registered names.
    """
    if stage is not None:
        return sorted(_REGISTRY.get(stage, {}).keys())
    return {s: sorted(names) for s, names in _REGISTRY.items()}


def clear() -> None:
    """Remove all registrations (primarily for tests)."""
    _REGISTRY.clear()
