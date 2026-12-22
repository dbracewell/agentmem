"""Source versions, the evidence budget and ``has_evidence`` (ADR-0019 §2-3)."""

from datetime import UTC, datetime, timedelta

import pytest

from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import (
    Chunk,
    ClaimStatus,
    ClaimView,
    CommunitySummary,
    Document,
    SearchResult,
    SourcePassage,
)
from agentmem.query.fallback import SourceFallback
from agentmem.query.synthesis import AnswerSynthesizer
from agentmem.store.duckdb_store import DuckDBStore

T0 = datetime(2024, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)


@pytest.fixture
def embedder():
    return HashingEmbedder(dim=64)


@pytest.fixture
def store(fixed_clock, embedder):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id=embedder.model_id, embed_dim=embedder.dim
    ) as opened:
        yield opened


def put(store, embedder, name, text, day, version=None):
    metadata = {"path": "chat/session"}
    if version is not None:
        metadata["version"] = version
    store.put_document(
        Document(
            source_id="src_1",
            path=f"observation:{name}",
            content_hash=text,
            mtime=T0 + day * DAY,
            tx_from=T0 + day * DAY,
            metadata=metadata,
        ),
        [
            Chunk(
                ord=0,
                text=text,
                text_hash=text,
                start_offset=0,
                end_offset=len(text),
                embedding=[float(x) for x in embedder.embed([text])[0]],
            )
        ],
    )


def texts(store, embedder, query, **kwargs):
    fallback = SourceFallback(store, embedder, Settings())
    vector = [float(x) for x in embedder.embed([query])[0]]
    return {p.text for p in fallback.passages(query, vector, [], **kwargs)}


def test_every_document_of_the_newest_version_is_eligible(store, embedder):
    put(store, embedder, "old", "port is 8000", 0, "s@0")
    put(store, embedder, "a", "port is 9200", 1, "s@1")
    put(store, embedder, "b", "the server logs to stderr", 1, "s@1")
    assert texts(store, embedder, "port is 9200") == {"port is 9200", "the server logs to stderr"}


def test_as_of_picks_the_version_current_then(store, embedder):
    put(store, embedder, "a", "port one", 0, "s@0")
    put(store, embedder, "b", "port two", 0, "s@0")
    put(store, embedder, "c", "port three", 5, "s@5")
    assert texts(store, embedder, "port", as_of=T0 + DAY) == {"port one", "port two"}


def test_without_a_version_only_the_single_newest_document_counts(store, embedder):
    put(store, embedder, "a", "port one", 0)
    put(store, embedder, "b", "port two", 1)
    assert texts(store, embedder, "port") == {"port two"}


def claim(number):
    return ClaimView(
        claim_id=f"c{number}",
        version_id=f"v{number}",
        subject_id="e1",
        subject="Alice",
        predicate="likes",
        object=f"thing{number}",
        valid_from=T0,
        tx_from=T0,
        status=ClaimStatus.ACTIVE,
        confidence=0.9,
    )


def passage(number, text):
    return SourcePassage(chunk_id=f"k{number}", path="p.md", at=T0, text=text, score=0.5)


def evidence_lines(prompt):
    return [line for line in prompt.splitlines() if line.startswith('["')]


def ask(result, passages, **limits):
    llm = ScriptedLLM({"answer": "x", "claim_ids": ["c1", "c2"], "passage_ids": ["k1", "k2", "k3"]})
    out = AnswerSynthesizer(llm).synthesize("q", result, passages, **limits)
    assert out is not None
    return out, evidence_lines(llm.prompts[0])


def test_passage_max_chars_cuts_each_passage():
    long = [passage(1, "y" * 2000)]
    _, default = ask(SearchResult(), long)
    assert default[0].count("y") == 800
    _, raised = ask(SearchResult(), long, passage_max_chars=1500)
    assert raised[0].count("y") == 1500


def test_context_limit_counts_claims_first_then_passages_in_rank_order():
    result = SearchResult(claims=[claim(1), claim(2)])
    passages = [passage(1, "a" * 50), passage(2, "b" * 500), passage(3, "c")]
    _, unlimited = ask(result, passages)
    assert len(unlimited) == 5
    limit = len("\n".join(unlimited[:3]))

    out, shown = ask(result, passages, context_max_chars=limit)
    assert shown == unlimited[:3]
    assert len("\n".join(shown)) <= limit
    # What did not fit cannot be cited; a later, shorter passage does not jump the queue.
    assert out.cited_chunk_ids == ["k1"]

    out, shown = ask(result, passages, context_max_chars=limit - 1)
    assert shown == unlimited[:2]
    assert out.cited_claim_ids == ["c1", "c2"]
    assert out.cited_chunk_ids == []


def test_a_limit_nothing_fits_in_means_no_evidence_and_no_call():
    llm = ScriptedLLM()
    synth = AnswerSynthesizer(llm)
    result = SearchResult(claims=[claim(1)])
    assert synth.synthesize("q", result, [passage(1, "a")], context_max_chars=10) is None
    assert synth.has_evidence(result, context_max_chars=10) is False
    assert synth.has_evidence(result) is True
    assert llm.calls == []


@pytest.mark.parametrize("key", ["passage_max_chars", "context_max_chars"])
def test_the_limits_must_be_positive(key):
    with pytest.raises(ValueError):
        Settings.model_validate({"query": {key: 0}})


def test_query_settings_defaults():
    query = Settings().query
    assert query.passage_max_chars == 800
    assert query.context_max_chars is None


def test_context_limit_counts_summaries_before_passages():
    result = SearchResult(
        claims=[claim(1)],
        communities=[CommunitySummary(community_id="m1", summary="summary text", score=0.9)],
    )
    passages = [passage(1, "a" * 40), passage(2, "b" * 40)]
    llm = ScriptedLLM({"answer": "x", "claim_ids": ["c1"], "passage_ids": ["k1", "k2"]})
    AnswerSynthesizer(llm).synthesize("q", result, passages)
    prompt = llm.prompts[0]
    claim_line = next(line for line in prompt.splitlines() if line.startswith('["c1"'))
    summary_line = '"summary text"'
    passage_lines = [line for line in prompt.splitlines() if line.startswith('["k')]
    assert summary_line in prompt
    assert len(passage_lines) == 2

    limit = len("\n".join([claim_line, summary_line, passage_lines[0]]))
    llm = ScriptedLLM({"answer": "x", "claim_ids": ["c1"], "passage_ids": ["k1", "k2"]})
    out = AnswerSynthesizer(llm).synthesize("q", result, passages, context_max_chars=limit)
    assert out is not None and out.cited_chunk_ids == ["k1"]
    assert claim_line in llm.prompts[0] and summary_line in llm.prompts[0]
    assert passage_lines[0] in llm.prompts[0] and passage_lines[1] not in llm.prompts[0]

    llm = ScriptedLLM({"answer": "x", "claim_ids": ["c1"], "passage_ids": ["k1", "k2"]})
    out = AnswerSynthesizer(llm).synthesize("q", result, passages, context_max_chars=limit - 1)
    assert out is not None and out.cited_chunk_ids == []
    assert claim_line in llm.prompts[0] and summary_line in llm.prompts[0]
    assert "Source passages" not in llm.prompts[0]
