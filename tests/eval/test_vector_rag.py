import json
from datetime import UTC, datetime

import numpy as np
import pytest

from agentmem.config import IngestSettings
from agentmem.embed.base import normalize_rows
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.baselines.vector_rag import NO_ANSWER, VectorRAG
from agentmem.eval.types import BenchInput
from agentmem.llm.base import LLMError


class SynonymEmbedder:
    """Knows that "car" and "automobile" mean the same, and nothing else."""

    dim = 2
    model_id = "synonyms"

    def embed(self, texts):
        vehicle = [any(w in text.lower() for w in ("car", "automobile")) for text in texts]
        rows = [[1.0, 0.0] if found else [0.0, 1.0] for found in vehicle]
        return normalize_rows(np.array(rows, dtype=np.float32))


def at(month: int) -> datetime:
    return datetime(2025, month, 1, tzinfo=UTC)


def note(text: str, month: int = 1, source: str | None = None) -> BenchInput:
    return BenchInput(text=text, at=at(month), source=source)


FIXTURE = [
    note("Lunch was soup."),
    note("Rain fell all week."),
    note("Ticket ZX81 remains open."),
    note("Sam bought a new car."),
]


def texts(passages) -> list[str]:
    return [passage.text for passage in passages]


def prompt_data(prompt: str) -> dict:
    return json.loads(next(line for line in prompt.splitlines() if line.startswith("{")))


def test_is_a_memory_system(hashing_embedder, scripted_llm):
    assert isinstance(VectorRAG(hashing_embedder, scripted_llm), MemorySystem)


def test_retrieval_finds_lexical_and_embedding_matches(scripted_llm):
    rag = VectorRAG(SynonymEmbedder(), scripted_llm, top_k=2)
    rag.ingest(FIXTURE)

    found = texts(rag.retrieve("Which automobile is in ZX81?"))

    assert sorted(found) == ["Sam bought a new car.", "Ticket ZX81 remains open."]


def test_bm25_prefers_the_rarer_word(hashing_embedder, scripted_llm):
    rag = VectorRAG(hashing_embedder, scripted_llm, top_k=1)
    rag.ingest([note("apple banana"), note("apple cherry"), note("apple quince")])

    assert texts(rag.retrieve("apple quince")) == ["apple quince"]


def test_answer_sends_the_retrieved_passages_to_the_model(scripted_llm):
    scripted_llm.queue(" A car.\n")
    rag = VectorRAG(SynonymEmbedder(), scripted_llm, top_k=1)
    rag.ingest([note("Lunch was soup."), note("Sam bought a new car.", 3, "session-2")])

    assert rag.answer("What automobile does Sam have?") == "A car."

    data = prompt_data(scripted_llm.prompts[0])
    assert data["question"] == "What automobile does Sam have?"
    assert data["passages"] == [
        {"date": at(3).isoformat(), "source": "session-2", "text": "Sam bought a new car."}
    ]
    assert "current state" in scripted_llm.prompts[0]


def test_passages_are_given_oldest_first(hashing_embedder, scripted_llm):
    scripted_llm.queue("Berlin")
    rag = VectorRAG(hashing_embedder, scripted_llm)
    rag.ingest([note("Ann lives in Paris.", 1), note("Ann lives in Berlin.", 2)])

    rag.answer("Where does Ann live? Berlin?")

    passages = prompt_data(scripted_llm.prompts[0])["passages"]
    assert [p["text"] for p in passages] == ["Ann lives in Paris.", "Ann lives in Berlin."]


def test_as_of_hides_later_inputs(hashing_embedder, scripted_llm):
    scripted_llm.queue("Paris")
    rag = VectorRAG(hashing_embedder, scripted_llm)
    rag.ingest([note("Ann lives in Paris.", 1), note("Ann lives in Berlin.", 5)])

    assert texts(rag.retrieve("Where does Ann live?", at(1))) == ["Ann lives in Paris."]
    rag.answer("Where does Ann live?", at(3))

    assert "Berlin" not in scripted_llm.prompts[0]
    assert f"as of {at(3).isoformat()}" in scripted_llm.prompts[0]


def test_reset_leaves_nothing_from_earlier_items(hashing_embedder, scripted_llm):
    rag = VectorRAG(hashing_embedder, scripted_llm)
    rag.ingest([note("The password is swordfish.")])

    rag.reset()

    assert rag.retrieve("password swordfish") == []
    assert rag.answer("What is the password?") == NO_ANSWER
    assert scripted_llm.calls == []

    rag.ingest([note("The door is blue.")])
    assert texts(rag.retrieve("password swordfish")) == ["The door is blue."]


def test_ingest_accumulates_and_accepts_nothing(hashing_embedder, scripted_llm):
    rag = VectorRAG(hashing_embedder, scripted_llm)
    rag.ingest([])
    rag.ingest([note("   \n  ")])
    assert rag.retrieve("anything") == []

    rag.ingest([note("one")])
    rag.ingest([note("two")])
    assert sorted(texts(rag.retrieve("one two"))) == ["one", "two"]


def test_long_inputs_are_split_by_the_chunker(hashing_embedder, scripted_llm):
    settings = IngestSettings(chunk_max_chars=40, chunk_overlap_chars=0)
    rag = VectorRAG(hashing_embedder, scripted_llm, ingest_settings=settings)
    rag.ingest([note("alpha " * 20)])

    found = texts(rag.retrieve("alpha"))

    assert len(found) > 1
    assert all(len(text) <= 40 for text in found)


def test_file_like_sources_are_chunked_as_that_kind(hashing_embedder, scripted_llm):
    rag = VectorRAG(hashing_embedder, scripted_llm)
    rag.ingest([note("# One\n\nfirst\n\nstill first\n\n# Two\n\nsecond", source="notes.md")])

    assert sorted(texts(rag.retrieve("first second"))) == [
        "# One\n\nfirst\n\nstill first",
        "# Two\n\nsecond",
    ]


def test_model_failures_are_not_hidden(hashing_embedder, scripted_llm):
    scripted_llm.queue(LLMError("down"))
    rag = VectorRAG(hashing_embedder, scripted_llm)
    rag.ingest([note("something")])

    with pytest.raises(LLMError):
        rag.answer("something?")


@pytest.mark.parametrize(("top_k", "candidates"), [(0, 10), (5, 4)])
def test_invalid_limits_are_rejected(hashing_embedder, scripted_llm, top_k, candidates):
    with pytest.raises(ValueError):
        VectorRAG(hashing_embedder, scripted_llm, top_k=top_k, candidates=candidates)


def test_rrf_combines_dense_and_lexical_signals_across_candidates(scripted_llm):
    rag = VectorRAG(SynonymEmbedder(), scripted_llm, top_k=3, candidates=3)
    rag.ingest(
        [
            note("Lunch was soup."),
            note("Rain fell all week."),
            note("Sam bought a red car."),
            note("Sam drove his car to ZX81."),
            note("Ticket ZX81 remains open."),
        ]
    )

    found = texts(rag.retrieve("Which automobile is in ZX81?"))

    assert found == [
        "Sam drove his car to ZX81.",
        "Sam bought a red car.",
        "Ticket ZX81 remains open.",
    ]


def test_lexical_matching_normalizes_case_and_snake_case(scripted_llm):
    rag = VectorRAG(SynonymEmbedder(), scripted_llm, top_k=1)
    rag.ingest(
        [
            note("Alpha beta gamma."),
            note("Delta epsilon zeta."),
            note("Set max_retry_count to 5."),
        ]
    )

    assert texts(rag.retrieve("What is RETRY?")) == ["Set max_retry_count to 5."]


def test_as_of_before_all_inputs_returns_no_answer_without_calling_llm(
    hashing_embedder, scripted_llm
):
    rag = VectorRAG(hashing_embedder, scripted_llm)
    rag.ingest([note("Ann lives in Paris.", 3)])

    assert rag.retrieve("Where does Ann live?", at(2)) == []
    assert rag.answer("Where does Ann live?", at(2)) == NO_ANSWER
    assert scripted_llm.calls == []


def test_punctuation_only_passages_and_queries_do_not_fail(hashing_embedder, scripted_llm):
    rag = VectorRAG(hashing_embedder, scripted_llm)
    rag.ingest([note("???"), note("...")])

    assert texts(rag.retrieve("!!!")) == ["???", "..."]


def test_reset_isolates_full_answer_lifecycle(hashing_embedder, scripted_llm):
    scripted_llm.queue("swordfish", "blue")
    rag: MemorySystem = VectorRAG(hashing_embedder, scripted_llm)
    rag.reset()

    rag.ingest(items=[note("The password is swordfish.", 1)])
    assert rag.answer(question="What is the password?", as_of=at(2)) == "swordfish"

    rag.reset()
    rag.ingest(items=[note("The door is blue.", 1)])
    assert rag.answer(question="What is the password?", as_of=None) == "blue"

    second_data = prompt_data(scripted_llm.prompts[1])
    assert [p["text"] for p in second_data["passages"]] == ["The door is blue."]
    assert "swordfish" not in scripted_llm.prompts[1]
