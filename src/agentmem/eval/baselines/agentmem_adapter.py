"""AgentMem as a benchmarked ``MemorySystem`` (architecture §2 Eval, §4.4).

Each ``reset`` opens a fresh in-memory ``MemoryEngine``, so runs cannot leak into each other.
Inputs are added as observations dated at their own time; the Gardener runs once after each
``ingest`` (nothing runs under the ``disable_gardener`` ablation). A question is answered from
``engine.answer`` by the synthesis model: claims first, source passages when needed (ADR-0012).
"""

import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from agentmem.config import Settings
from agentmem.embed.base import Embedder
from agentmem.engine import MemoryEngine
from agentmem.eval.diagnosis import diagnose
from agentmem.eval.types import BenchInput
from agentmem.ingest.loaders import detect_kind
from agentmem.ingest.pipeline import ExtractionFailed
from agentmem.ingest.project import project_name
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.query.synthesis import AnswerSynthesizer, Synthesis

logger = logging.getLogger(__name__)

NO_ANSWER = "I don't know."
"""The answer, without a model call, when memory holds nothing relevant."""


class AgentMemSystem:
    """A ``MemorySystem`` backed by a ``MemoryEngine`` on an in-memory store."""

    def __init__(
        self, settings: Settings, embedder: Embedder, router: ModelRouter, *, top_k: int = 10
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        # Only the store location changes; the ablation flags and limits stay as configured.
        self._settings = settings.model_copy(update={"db_path": ":memory:"})
        self._embedder = embedder
        self._router = router
        self._top_k = top_k
        self._engine: MemoryEngine | None = None
        self._router_closed = False
        self._chunks = 0
        self._failed = 0
        self._retrieved: set[str] = set()
        self._last_as_of: datetime | None = None
        self._fallback = False
        self._best_score: float | None = None
        self._cited_paths: list[str] = []

    def reset(self) -> None:
        self._retrieved = set()
        self._last_as_of = None
        self._fallback = False
        self._best_score = None
        self._cited_paths = []
        if self._engine is not None:
            self._engine.close()
        self._engine = MemoryEngine.open(
            self._settings, embedder=self._embedder, router=self._router
        )

    def close(self) -> None:
        """Close the last engine, then the router once. The router is shared by every engine."""
        engine, self._engine = self._engine, None
        try:
            if engine is not None:
                engine.close()
        finally:
            if not self._router_closed:
                self._router_closed = True
                self._router.close()

    def ingest(self, items: Sequence[BenchInput]) -> None:
        engine = self._open()
        limit = self._settings.max_observation_chars
        attempted = 0
        failures: list[ExtractionFailed] = []
        projects = _projects(items)
        for item in items:
            metadata = _metadata(item.source, projects)
            for piece in _pieces(item.text, limit):
                attempted += 1
                self._chunks += 1
                try:
                    engine.add_observation(
                        piece, source=_source(item.source), observed_at=item.at, metadata=metadata
                    )
                except ExtractionFailed as error:
                    self._failed += 1
                    failures.append(error)
                    logger.debug("extraction failed for one piece", exc_info=True)
        if attempted and len(failures) == attempted:
            raise ExtractionFailed(str(failures[0]))
        engine.run_gardener_once()

    def ingest_stats(self) -> dict[str, int]:
        """Pieces handed to extraction and pieces whose extraction failed, over all ingests."""
        return {"extraction_chunks": self._chunks, "extraction_failed": self._failed}

    def answer(self, question: str, as_of: datetime | None = None) -> str:
        synthesis = self.answer_with_citations(question, as_of)
        return synthesis.answer if synthesis is not None else NO_ANSWER

    def answer_with_citations(
        self, question: str, as_of: datetime | None = None
    ) -> Synthesis | None:
        """The engine's answer (claims, then source passages if needed) and its citations.

        The two-pass flow and the ``as_of`` rule for passages live in ``MemoryEngine.answer``.
        """
        engine = self._open()
        synthesizer = AnswerSynthesizer(self._router.client(TaskClass.SYNTHESIS))
        result = engine.answer(question, k=self._top_k, as_of=as_of, synthesizer=synthesizer)
        self._retrieved = {c.claim_id for c in result.claims} | {
            c.version_id for c in result.claims
        }
        self._last_as_of = as_of
        self._fallback = result.source_fallback
        self._best_score = result.best_claim_score
        self._cited_paths = list(dict.fromkeys(p.path for p in result.cited_passages))
        if result.answer is None:
            return None
        return Synthesis(
            result.answer,
            result.cited_claim_ids,
            True,
            [p.chunk_id for p in result.cited_passages],
        )

    def explain(self, gold_answer: str) -> dict[str, Any]:
        """Facts about the last answer for the result line (architecture §11.1).

        ``diagnosis`` is left out under ``eval.diagnose = false``; ``source_fallback`` is always
        reported, so the fallback count never depends on diagnosis.
        """
        info: dict[str, Any] = {
            "source_fallback": self._fallback,
            "best_claim_score": self._best_score,
            "cited_paths": list(self._cited_paths),
        }
        if self._settings.eval.diagnose:
            diagnosis = diagnose(self._open(), gold_answer, self._retrieved, self._last_as_of)
            info["diagnosis"] = diagnosis.model_dump(mode="json")
        return info

    def _open(self) -> MemoryEngine:
        if self._engine is None:
            self._engine = MemoryEngine.open(
                self._settings, embedder=self._embedder, router=self._router
            )
        return self._engine


def _source(source: str | None) -> str:
    return (source or "benchmark").strip()[:200] or "benchmark"


def _path_like(source: str | None) -> str | None:
    """``source`` stripped, if it names a supported file (``repo/serve.py``), else ``None``."""
    path = _source(source) if source else None
    return path if path is not None and detect_kind(Path(path)) is not None else None


def _group(path: str) -> tuple[str, str]:
    """The first segment of ``path`` and the rest (``repo/serve.py`` → ``repo``, ``serve.py``)."""
    head, _, rest = path.partition("/")
    return (head, rest) if rest else ("", head)


def _projects(items: Sequence[BenchInput]) -> dict[str, str | None]:
    """The project name of each group of path-like sources, from the newest version of each path."""
    newest: dict[str, dict[str, BenchInput]] = {}
    for item in items:
        path = _path_like(item.source)
        if path is None:
            continue
        group, rest = _group(path)
        files = newest.setdefault(group, {})
        if rest not in files or item.at >= files[rest].at:
            files[rest] = item
    return {
        group: project_name({rest: item.text for rest, item in files.items()})
        for group, files in newest.items()
    }


def _metadata(source: str | None, projects: dict[str, str | None]) -> dict[str, Any] | None:
    path = _path_like(source)
    if path is None:
        return None
    metadata: dict[str, Any] = {"path": path}
    name = projects.get(_group(path)[0])
    if name:
        metadata["project"] = name
    return metadata


def _pieces(text: str, limit: int) -> list[str]:
    """``text`` in pieces of at most ``limit`` characters, cut at whitespace where possible."""
    text = text.strip()
    pieces: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit + 1)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit + 1)
        if cut < limit // 2:
            cut = limit
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        pieces.append(text)
    return [piece for piece in pieces if piece]
