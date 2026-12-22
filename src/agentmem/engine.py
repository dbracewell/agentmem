"""``MemoryEngine``, the single facade over the store and the pipelines (architecture §4.1)."""

import logging
import os
import re
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Self

import numpy as np

from agentmem.clock import Clock, SystemClock
from agentmem.config import DEFAULT_CONFIG_FILE, Settings, build_manifest
from agentmem.embed.base import Embedder
from agentmem.embed.factory import create_embedder, embedding_identity
from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.predicates import Cardinality, PredicateRegistry
from agentmem.extract.resolver import EntityResolver
from agentmem.extract.temporal_anchor import parse_temporal_anchor
from agentmem.gardener import dedup
from agentmem.gardener.contradictions import ContradictionResolver
from agentmem.gardener.jobs import JobContext, run_jobs
from agentmem.gardener.scheduler import Gardener
from agentmem.ids import new_id
from agentmem.ingest.hashing import text_hash
from agentmem.ingest.loaders import detect_kind
from agentmem.ingest.pipeline import (
    ClaimExtractionStep,
    ExtractStep,
    IngestPipeline,
    add_report,
    no_extraction,
)
from agentmem.llm.base import LLMClient
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import (
    Chunk,
    Claim,
    ClaimLink,
    ClaimStatus,
    ClaimView,
    CommunitySummary,
    Document,
    Entity,
    GardenerReport,
    GraphStats,
    IngestError,
    IngestReport,
    MergeRecord,
    Model,
    ObservationResult,
    QueryType,
    SearchResult,
    Source,
    SourceKind,
    SourcePassage,
    Timeline,
)
from agentmem.query.fallback import SourceFallback
from agentmem.query.retrieval import HybridRetriever
from agentmem.query.router import MAX_QUERY_CHARS, QueryRouter
from agentmem.query.synthesis import AnswerSynthesizer, Synthesis
from agentmem.query.views import build_claim_view
from agentmem.store.duckdb_store import DuckDBStore

logger = logging.getLogger(__name__)

MAX_SEARCH_K = 100
"""The most results ``search`` returns per kind, whatever ``k`` is asked."""

MAX_SOURCE_CHARS = 200
"""The longest ``source`` string an observation stores."""

_DATE_IN_QUERY = re.compile(
    r"\b(?:\d{4}-\d{2}(?:-\d{2})?|(?:[A-Za-z]{3,9}\.? )?(?:\d{1,2}(?:st|nd|rd|th)?,? )?\d{4})\b"
)


def _date_in(query: str) -> datetime | None:
    """The first date the query states (``2023``, ``March 2023``, ``2023-03-05``), else None."""
    for match in _DATE_IN_QUERY.finditer(query[:MAX_QUERY_CHARS]):
        text = match.group(0)
        for candidate in (text, text[-4:]):
            value = parse_temporal_anchor(candidate).value
            if value is not None:
                return value
    return None


# Never scanned in a directory, besides hidden files and folders.
_SKIPPED_DIRS = frozenset({"node_modules", "__pycache__"})


class Evidence(Model):
    """What the store holds that matches a predicate (see ``MemoryEngine.evidence``)."""

    claims: list[ClaimView] = []
    """Matching current transaction versions of any status."""
    chunk_ids: list[str] = []
    """Matching chunks of current documents."""
    current_ids: list[str] = []
    """Version ids of ``claims`` that hold: active, and valid now (or at ``as_of``)."""


class MemoryEngine:
    """Open with ``MemoryEngine.open`` and ``close`` when done (or use as a context manager)."""

    def __init__(
        self,
        settings: Settings,
        store: DuckDBStore,
        embedder: Embedder,
        *,
        clock: Clock,
        router: ModelRouter | None = None,
        synthesis_llm: LLMClient | None = None,
        own_router: bool = False,
    ) -> None:
        self.settings = settings
        self._own_router = own_router
        self._query_router = QueryRouter()  # rules only: no model call to classify a query
        self._synthesizer = AnswerSynthesizer(synthesis_llm) if synthesis_llm is not None else None
        self._store = store
        self._clock = clock
        self._embedder = embedder
        self._router = router
        self._activity_callback: Callable[[], None] | None = None
        self._predicates = PredicateRegistry.load()
        self._observer: ClaimExtractionStep | None = None
        self._retriever = HybridRetriever(store, embedder)
        self._fallback = SourceFallback(store, embedder, settings)
        step: ExtractStep = no_extraction
        if router is None:
            logger.info("no model router: claims are not extracted")
        else:
            step = self._observer = ClaimExtractionStep(
                store,
                ClaimExtractor(
                    router.client(TaskClass.EXTRACTION),
                    max_retries=settings.extraction.max_retries,
                ),
                EntityResolver(store, embedder, settings.resolver, clock=clock),
                self._predicates,
                clock=clock,
                sources=settings.sources,
            )
        self._pipeline = IngestPipeline(
            store, embedder, settings=settings.ingest, clock=clock, extract=step
        )

    @classmethod
    def open(
        cls,
        settings: Settings,
        *,
        clock: Clock | None = None,
        embedder: Embedder | None = None,
        router: ModelRouter | None = None,
        synthesis_llm: LLMClient | None = None,
        own_router: bool = False,
    ) -> Self:
        """Open (and create or upgrade) the database at ``settings.db_path``.

        ``close`` closes the ``router`` only with ``own_router=True`` (ADR-0011): whoever creates
        a router closes it. The embedder is closed only when the engine created it.

        ``synthesis_llm`` is the synthesis-tier model; only with it does ``search`` return an
        ``answer``.

        Without an ``embedder``, the configured one is loaded at the first use, so that opening
        a database never needs a model. Raise ``StoreError`` if the database cannot be opened.
        """
        clock = clock or SystemClock()
        embedder = embedder or _LazyEmbedder(settings)
        store = DuckDBStore(
            settings.db_path,
            clock=clock,
            embed_model_id=embedder.model_id,
            embed_dim=embedder.dim,
        )
        engine = cls(
            settings,
            store,
            embedder,
            clock=clock,
            router=router,
            synthesis_llm=synthesis_llm,
            own_router=own_router,
        )
        try:
            store.insert_run_manifest(
                build_manifest(
                    settings,
                    started_at=clock.now(),
                    resolved_models=router.model_ids() if router is not None else None,
                )
            )
        except Exception:
            try:
                engine._close_owned()
            except Exception as close_error:
                # No message or traceback: HTTP client errors can carry secrets.
                logger.error("closing the model router failed: %s", type(close_error).__name__)
            finally:
                store.close()
            raise
        return engine

    def ingest_path(
        self,
        path: str | os.PathLike[str],
        *,
        skip: Sequence[str | os.PathLike[str]] = (),
        follow_symlinks: bool = True,
    ) -> IngestReport:
        """Ingest a file, or every supported file under a directory, if it changed.

        An explicit file path that is a symlink is followed unless ``follow_symlinks`` is False
        (the watcher passes False). Directory scans never follow symlinks.

        A directory scan skips hidden entries, symbolic links, dependency caches,
        ``agentmem.toml`` and the files in ``skip`` such as a custom config file (it may hold
        API keys). Failures of single files are in the report's ``errors``. Raise
        ``FileNotFoundError`` if ``path`` does not exist, ``ValueError`` if a ``~user`` in it
        is unknown, and ``EmbedderError`` if the embedding model cannot be loaded.
        """
        target = _absolute(path)
        skipped = set()
        for item in skip:
            try:
                skipped.add(os.path.realpath(_absolute(item)))
            except ValueError:
                continue
        if not os.path.exists(target):
            raise FileNotFoundError(f"no such file or directory: {target}")
        config_path = self.settings.config_path
        if config_path is not None:
            skipped.add(os.path.realpath(config_path))
        if self._in_cache(target):
            logger.info("skipping %r: it is in the model cache", target)
            return IngestReport(files_skipped=1)
        if not os.path.isdir(target) and os.path.realpath(target) in skipped:
            logger.info("skipping %r: it is a skipped file", target)
            return IngestReport(files_skipped=1)
        if isinstance(self._embedder, _LazyEmbedder):
            self._embedder.load()  # fail once here, not once per file
        try:
            return self._ingest_target(target, follow_symlinks, skipped)
        finally:
            if self._router is not None:
                self._resolve_contradictions()
            self._notify_activity()

    def _notify_activity(self) -> None:
        """Tell the attached Gardener (if any) that something happened; never raises."""
        callback = self._activity_callback
        if callback is None:
            return
        try:
            callback()
        except Exception:
            logger.exception("gardener activity callback failed")

    def _in_cache(self, target: str) -> bool:
        """Whether ``target`` is the model cache directory or inside it."""
        cache = self.settings.embedding.cache_dir.resolve()
        real = Path(os.path.realpath(target))
        return real == cache or cache in real.parents

    def _ingest_target(
        self, target: str, follow_symlinks: bool = True, skipped: set[str] | None = None
    ) -> IngestReport:
        skipped = skipped or set()
        if not os.path.isdir(target):
            if skipped and os.path.realpath(target) in skipped:
                return IngestReport(files_skipped=1)
            return self._pipeline.ingest_file(target, follow_symlinks=follow_symlinks)

        report = IngestReport()

        def unreadable(error: OSError) -> None:
            report.errors.append(
                IngestError(path=str(error.filename), message=f"cannot read: {error.strerror}")
            )

        cache = self.settings.embedding.cache_dir.resolve()

        for folder, directories, names in os.walk(target, onerror=unreadable):
            directories[:] = sorted(
                name
                for name in directories
                if not name.startswith(".")
                and name not in _SKIPPED_DIRS
                and Path(folder, name).resolve() != cache
            )
            for name in sorted(names):
                file = Path(folder, name)
                if name.startswith(".") or name == DEFAULT_CONFIG_FILE or detect_kind(file) is None:
                    continue
                if skipped and os.path.realpath(file) in skipped:
                    continue
                if file.is_symlink():
                    # It could point anywhere, for example at a private key.
                    logger.info("skipping symbolic link %r", str(file))
                    report.files_skipped += 1
                    continue
                add_report(report, self._pipeline.ingest_file(file, follow_symlinks=False))
        return report

    def delete_path(self, path: str | os.PathLike[str]) -> IngestReport:
        """Forget a deleted file, or every ingested file under a deleted directory."""
        target = _absolute(path)
        prefix = os.path.join(target, "")
        report = IngestReport()
        for document in self._store.list_current_documents():
            if document.path == target or document.path.startswith(prefix):
                add_report(report, self._pipeline.delete_file(document.path))
        if report.claims_retracted:
            # A retracted successor must hand its place back to the claim it had closed.
            # Multi-valued keys have no successors, so they are left for the Gardener sweep.
            self._resolve_contradictions(single_valued_only=True)
        return report

    def add_observation(
        self,
        text: str,
        *,
        source: str = "agent",
        observed_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ObservationResult:
        """Record a note from an agent and extract its claims like an ingested file.

        The text is data: it is size-capped and delimited in the prompt. Claims without a date
        of their own are valid from ``observed_at`` (default: now). Raise ``ValueError`` for
        an empty or too long text, a naive ``observed_at`` or an empty ``source``; nothing is
        written then.
        """
        result = self._add_observation(text, source, observed_at, metadata)
        self._notify_activity()
        return result

    def _add_observation(
        self,
        text: str,
        source: str,
        observed_at: datetime | None,
        metadata: dict[str, Any] | None,
    ) -> ObservationResult:
        if not text.strip():
            raise ValueError("text must not be empty")
        limit = self.settings.max_observation_chars
        if len(text) > limit:
            raise ValueError(f"text is longer than {limit} characters")
        source = source.strip()[:MAX_SOURCE_CHARS]
        if not source:
            raise ValueError("source must not be empty")
        if observed_at is not None and observed_at.tzinfo is None:
            raise ValueError("observed_at must be timezone-aware")

        now = self._clock.now()
        vector = self._embedder.embed([text])[0]
        chunk = Chunk(
            ord=0,
            text=text,
            text_hash=text_hash(text),
            start_offset=0,
            end_offset=len(text),
            embedding=[float(x) for x in vector],
        )
        result = ObservationResult(observation_id=new_id("obs"))
        with self._store.transaction():
            known = [
                s
                for s in self._store.list_sources()
                if s.kind is SourceKind.OBSERVATION and s.root_path == source
            ]
            if known:
                source_id = known[0].source_id
            else:
                created = Source(root_path=source, kind=SourceKind.OBSERVATION, added_at=now)
                self._store.add_source(created)
                source_id = created.source_id
            written = self._store.put_document(
                Document(
                    source_id=source_id,
                    path=f"observation:{result.observation_id}",
                    content_hash=text_hash(text),
                    mtime=observed_at or now,
                    tx_from=now,
                    metadata={**(metadata or {}), "source": source},
                ),
                [chunk],
            )
        if self._observer is None:
            return result
        report = self._observer(written.document, written.chunks[0], observed_at)
        result.claims_added = report.claims_added
        result.entities_created = report.entities_created
        result.claims_superseded = self._resolve_contradictions()
        return result

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        mode: str | None = None,
    ) -> SearchResult:
        """Hybrid retrieval: snippets, entities and claims (current, or as of a time).

        Raise ``ValueError`` for ``k < 1``, a naive time or an unknown ``mode``.
        """
        return self._answer(query, k, as_of, known_at, mode, self._synthesizer)

    def _search(
        self,
        query: str,
        k: int,
        as_of: datetime | None,
        known_at: datetime | None,
        mode: str | None,
    ) -> SearchResult:
        if mode not in (None, "hybrid"):
            raise ValueError(f"unknown search mode {mode!r}")
        if k < 1:
            raise ValueError("k must be at least 1")
        k = min(k, MAX_SEARCH_K)
        for value in (as_of, known_at):
            if value is not None and value.tzinfo is None:
                raise ValueError("times must be timezone-aware")
        if mode == "hybrid":
            query_type = QueryType.HYBRID
        else:
            query_type = self._query_router.classify(query)
        result: SearchResult | None = None
        if query_type is QueryType.TEMPORAL:
            result = self._search_temporal(query, k, as_of, known_at)
        elif query_type is QueryType.GLOBAL:
            result = self._search_global(query, k)
        fell_back = False
        if result is None:  # factual and hybrid queries use hybrid retrieval directly
            result = self._retriever.retrieve(query, k=k, as_of=as_of, known_at=known_at)
            route = query_type.value
        elif not (result.claims or result.communities):
            fell_back = True
            result = self._retriever.retrieve(query, k=k, as_of=as_of, known_at=known_at)
            route = "hybrid"
        else:
            route = query_type.value
        result.query_type = query_type
        result.route = route
        result.fell_back = fell_back
        return result

    def answer(
        self,
        query: str,
        *,
        k: int = 10,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
        synthesizer: AnswerSynthesizer | None = None,
    ) -> SearchResult:
        """Retrieve, then synthesize an answer, with source passages when claims are not enough.

        The two-pass flow of ADR-0012 §1 follows ``settings.ablation.source_fallback``: ``off``
        shows the model claims and community summaries only (one call); ``always`` adds source
        passages (one call); ``auto`` asks with claims only, and adds passages (a second call) when
        there are no claims, the best claim score is below ``query.fallback_min_claim_score``
        (then the first call is skipped) or the model says it cannot answer. Snippets are never
        shown: passages replace them. ``synthesizer`` defaults to the engine's own; without any,
        the result has no answer. The evidence is limited by ``query.passage_max_chars`` and
        ``query.context_max_chars``; ``synthesis_failed`` is set when a model call failed or its
        reply was unusable. Raise ``ValueError`` as ``search`` does.
        """
        return self._answer(query, k, as_of, known_at, None, synthesizer or self._synthesizer)

    def _answer(
        self,
        query: str,
        k: int,
        as_of: datetime | None,
        known_at: datetime | None,
        mode: str | None,
        synthesizer: AnswerSynthesizer | None,
    ) -> SearchResult:
        result = self._search(query, k, as_of, known_at, mode)
        if synthesizer is not None:
            self._synthesize(query, result, as_of, known_at, synthesizer)
        self._notify_activity()
        return result

    def _synthesize(
        self,
        query: str,
        result: SearchResult,
        as_of: datetime | None,
        known_at: datetime | None,
        synthesizer: AnswerSynthesizer,
    ) -> None:
        mode = self.settings.ablation.source_fallback
        # Snippets are current text (they would show a later fact as of a time) and passages
        # replace them, so the model sees claims and community summaries only. Summaries are
        # current too, so with ``as_of`` only claims are shown.
        base = result.model_copy(
            update={"snippets": [], **({"communities": []} if as_of is not None else {})}
        )
        passage_chars = self.settings.query.passage_max_chars
        context_chars = self.settings.query.context_max_chars

        def ask(passages: Sequence[SourcePassage] = ()) -> Synthesis | None:
            synthesis = synthesizer.synthesize(
                query,
                base,
                passages,
                passage_max_chars=passage_chars,
                context_max_chars=context_chars,
            )
            if synthesis is None and synthesizer.has_evidence(
                base,
                passages,
                passage_max_chars=passage_chars,
                context_max_chars=context_chars,
            ):
                result.synthesis_failed = True
            return synthesis

        if mode == "off":
            self._apply(result, ask(), [], False)
            return
        vector = [float(x) for x in self._embedder.embed([query])[0]]
        result.best_claim_score = self._fallback.best_claim_score(vector, result.claims)
        score = result.best_claim_score
        weak = score is None or score < self.settings.query.fallback_min_claim_score
        first = None
        if mode == "auto" and not weak:
            first = ask()
            if first is None or first.answerable:
                self._apply(result, first, [], False)
                return
        passages = self._fallback.passages(
            query, vector, result.claims, as_of=as_of, known_at=known_at
        )
        passages = synthesizer.fitting_passages(
            base, passages, passage_max_chars=passage_chars, context_max_chars=context_chars
        )
        if not passages and first is not None:
            self._apply(result, first, [], False)  # nothing to add: keep the first answer
            return
        second = ask(passages)
        if second is None and first is not None:
            self._apply(result, first, [], False)
            return
        self._apply(result, second, passages, bool(passages))

    @staticmethod
    def _apply(
        result: SearchResult,
        synthesis: Synthesis | None,
        passages: list[SourcePassage],
        used_passages: bool,
    ) -> None:
        if synthesis is None:
            return
        result.answer = synthesis.answer
        result.cited_claim_ids = synthesis.cited_claim_ids
        by_id = {p.chunk_id: p for p in passages}
        result.cited_passages = [by_id[c] for c in synthesis.cited_chunk_ids if c in by_id]
        result.source_fallback = used_passages

    def _search_temporal(
        self, query: str, k: int, as_of: datetime | None, known_at: datetime | None
    ) -> SearchResult:
        """Claims of the entities the query names: as of its date, else their full history."""
        when = as_of or _date_in(query)
        claims: list[ClaimView] = []
        for entity_id in self._retriever.named_entities(query):
            if when is not None:
                found = self._store.query_as_of(entity_id, when, known_at=known_at)
            else:
                found = [e.claim for e in self._store.query_timeline(entity_id)]
                if known_at is not None:
                    found = [c for c in found if c.tx_from <= known_at]
            claims.extend(self._retriever.view_claim(c, known_at=known_at) for c in found)
        claims.sort(key=lambda c: (c.valid_from, c.tx_from, c.version_id))
        return SearchResult(claims=claims[:k])

    def _search_global(self, query: str, k: int) -> SearchResult:
        """The community summaries closest to the query."""
        vec = [float(x) for x in self._embedder.embed([query])[0]]
        hits = [h for h in self._store.search_communities(vec, k) if h.score > 0]
        return SearchResult(
            communities=[
                CommunitySummary(
                    community_id=h.community.community_id,
                    summary=h.community.summary,
                    score=h.score,
                )
                for h in hits
            ]
        )

    def current_state(self, subject: str, predicate: str | None = None) -> list[ClaimView]:
        """The claims that hold now for ``subject`` (a name or alias), optionally by predicate."""
        return [
            self._view(c)
            for entity in self._subjects(subject)
            for c in self._store.query_current(
                entity.entity_id, predicate=self._predicate(predicate)
            )
        ]

    def as_of(
        self,
        subject: str,
        t: datetime,
        predicate: str | None = None,
        known_at: datetime | None = None,
    ) -> list[ClaimView]:
        """The claims that were valid at ``t``; with ``known_at``, as believed at that time."""
        return [
            self._view(c, known_at=known_at)
            for entity in self._subjects(subject)
            for c in self._store.query_as_of(
                entity.entity_id, t, predicate=self._predicate(predicate), known_at=known_at
            )
        ]

    def timeline(self, subject: str, predicate: str | None = None) -> Timeline:
        """Every version of what is known about ``subject``, with ``SUPERSEDED_BY`` links."""
        entities = self._subjects(subject)
        result = Timeline(subject=subject, predicate=predicate)
        if not entities:
            return result
        result.canonical_name = entities[0].name
        result.aliases = [a.alias for a in self._store.list_aliases(entities[0].entity_id)]
        entries = [
            entry
            for entity in entities
            for entry in self._store.query_timeline(
                entity.entity_id, predicate=self._predicate(predicate)
            )
        ]
        result.entries = [self._view(e.claim, e.superseded_by) for e in entries]
        return result

    def evidence(
        self, matches: Callable[[str], bool], *, as_of: datetime | None = None
    ) -> Evidence:
        """Claims (``"subject predicate object"``) and chunk texts for which ``matches`` is true.

        Read only. ``as_of`` decides which matching claims are listed in ``current_ids``.
        """
        claims: list[ClaimView] = []
        current: list[str] = []
        for claim in self._store.list_current_claims():
            view = self._view(claim)
            if not matches(f"{view.subject} {view.predicate} {view.object}"):
                continue
            claims.append(view)
            # As of a past time a superseded claim counts too, like ``query_as_of``.
            allowed = (
                (ClaimStatus.ACTIVE,)
                if as_of is None
                else (
                    ClaimStatus.ACTIVE,
                    ClaimStatus.SUPERSEDED,
                )
            )
            if view.status not in allowed:
                continue
            if as_of is None:
                holds = view.valid_to is None
            else:
                holds = view.valid_from <= as_of and (
                    view.valid_to is None or as_of < view.valid_to
                )
            if holds:
                current.append(view.version_id)
        chunk_ids = [c.chunk_id for c in self._store.iter_current_chunks() if matches(c.text)]
        return Evidence(claims=claims, chunk_ids=chunk_ids, current_ids=current)

    def _subjects(self, subject: str) -> list[Entity]:
        return self._store.find_entities(subject)

    def _predicate(self, predicate: str | None) -> str | None:
        return None if predicate is None else self._predicates.normalize(predicate)

    def _entity_name(self, entity_id: str) -> str:
        entity = self._store.get_canonical_entity(entity_id)
        return entity.name if entity else entity_id

    def _link_holds(self, claim: Claim, link: ClaimLink) -> bool:
        """Whether a ``SUPERSEDED_BY`` link still describes the chain (links are never retired)."""
        target = self._store.get_claim(link.to_claim_id)
        return (
            claim.status is ClaimStatus.SUPERSEDED
            and target is not None
            and target.status in (ClaimStatus.ACTIVE, ClaimStatus.SUPERSEDED)
            and target.valid_from >= claim.valid_from
        )

    def _view(
        self,
        claim: Claim,
        links: Sequence[ClaimLink] | None = None,
        known_at: datetime | None = None,
    ) -> ClaimView:
        return build_claim_view(
            self._store, claim, known_at=known_at, links=links, link_holds=self._link_holds
        )

    def _resolve_contradictions(self, *, single_valued_only: bool = False) -> int:
        """Resolve the keys of the claims written since the last resolution.

        Return the number of claims that were superseded. Nothing is resolved under
        ``--disable-gardener``: both claims stay active (append-only).
        """
        if self.settings.ablation.disable_gardener:
            return 0
        try:
            keys = self._store.list_unconsolidated_keys()
            if single_valued_only:
                keys = [
                    key
                    for key in keys
                    if self._predicates.cardinality(key.predicate) is Cardinality.SINGLE
                ]
            if keys:
                return (
                    ContradictionResolver(
                        self._store,
                        self._predicates,
                        review_margin=self.settings.gardener.review_margin,
                        overwrite_only=self.settings.ablation.overwrite_only,
                    )
                    .resolve(keys)
                    .superseded
                )
        except Exception:
            # The Gardener sweep picks the keys up again, as they stay unconsolidated.
            logger.exception("inline contradiction resolution failed")
        return 0

    def _job_context(self) -> JobContext:
        llm = self._router.client(TaskClass.GARDENER) if self._router is not None else None
        return JobContext(
            self._store,
            self.settings,
            self._predicates,
            clock=self._clock,
            llm=llm,
            embedder=self._embedder,
        )

    def run_gardener_once(self, jobs: Sequence[str] | None = None) -> GardenerReport:
        """Run the named Gardener jobs (all by default) once; one ``gardener_runs`` row each.

        Raise ``ValueError`` for an unknown job name. Nothing runs under ``--disable-gardener``.
        """
        return run_jobs(self._job_context(), jobs)

    def gardener(self) -> Gardener:
        """A Gardener thread for this engine's store; the caller starts and stops it."""
        gardener = Gardener(self._job_context(), clock=self._clock)
        self._activity_callback = gardener.notify_activity
        return gardener

    def list_merges(self) -> list[MergeRecord]:
        """The merge audit log, newest first, undone merges included."""
        return self._store.list_merges()

    def undo_merge(self, merge_id: str) -> MergeRecord:
        """Undo a merge. Raise ``MergeError`` for an unknown or already undone merge."""
        return dedup.undo(
            self._store,
            merge_id,
            registry=self._predicates,
            overwrite_only=self.settings.ablation.overwrite_only,
        )

    def document_paths(self) -> list[str]:
        """The paths of the files that are currently ingested."""
        return [document.path for document in self._store.list_current_documents()]

    def stats(self) -> GraphStats:
        return self._store.graph_stats()

    def _close_owned(self) -> None:
        """Close the router if this engine owns it, and the embedder if it created it."""
        try:
            if self._own_router and self._router is not None:
                self._router.close()
        finally:
            if isinstance(self._embedder, _LazyEmbedder):
                self._embedder.close()

    def close(self) -> None:
        try:
            self._close_owned()
        finally:
            self._store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class _LazyEmbedder:
    """The configured embedder, created when first needed."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._loaded: Embedder | None = None
        self.model_id, self.dim = embedding_identity(settings)

    def load(self) -> Embedder:
        if self._loaded is None:
            self._loaded = create_embedder(self._settings)
        return self._loaded

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self.load().embed(texts)

    def close(self) -> None:
        """Close the embedder this object created, if it was loaded and can be closed."""
        loaded, self._loaded = self._loaded, None
        close = getattr(loaded, "close", None)
        if close is not None:
            close()


def _absolute(path: str | os.PathLike[str]) -> str:
    """Make ``path`` absolute. Raise ``ValueError`` if a ``~user`` cannot be expanded."""
    try:
        return os.path.abspath(Path(path).expanduser())
    except RuntimeError as error:
        raise ValueError(f"cannot expand the home directory in {str(path)!r}") from error
