import threading
from datetime import timedelta

import pytest

from agentmem.config import AblationSettings, RunManifest
from agentmem.models import Chunk, Document, GardenerRun, IngestLogEntry, Source, SourceKind
from agentmem.store.base import StoreError
from agentmem.store.duckdb_store import DuckDBStore

HOUR = timedelta(hours=1)


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        yield opened


def document(clock, path="a.md", content_hash="h1", **extra):
    return Document(
        source_id="src_1",
        path=path,
        content_hash=content_hash,
        mtime=clock.now(),
        tx_from=clock.now(),
        **extra,
    )


def chunk(ord_, text, embedding=None):
    return Chunk(
        ord=ord_,
        text=text,
        text_hash=f"hash-{text}",
        start_offset=0,
        end_offset=len(text),
        embedding=embedding,
    )


def test_sources_round_trip(store, fixed_clock):
    source = Source(root_path="/notes", kind=SourceKind.MARKDOWN, added_at=fixed_clock.now())
    store.add_source(source)

    assert store.get_source(source.source_id) == source
    assert store.list_sources() == [source]
    assert store.get_source("src_missing") is None
    with pytest.raises(StoreError):
        store.add_source(source)


def test_document_and_chunks_round_trip(store, fixed_clock):
    first = document(fixed_clock, metadata={"title": "A", "tags": ["x"]})
    piece = chunk(0, "one", [1.0, 0.0, 0.5]).model_copy(update={"page": 2, "heading": "H"})

    written = store.put_document(first, [piece])

    assert written.previous_doc_id is None and written.carried == {}
    assert store.get_current_document("a.md") == first
    assert store.get_document(first.doc_id) == first
    assert store.get_chunks(first.doc_id) == written.chunks
    assert store.get_chunk(piece.chunk_id) == written.chunks[0]
    assert written.chunks[0].doc_id == first.doc_id
    assert written.chunks[0].tx_from == fixed_clock.now()


def test_new_version_closes_the_previous_one_and_keeps_history(store, fixed_clock):
    first = document(fixed_clock)
    old = store.put_document(
        first, [chunk(0, "same", [1.0, 0.0, 0.0]), chunk(1, "gone", [0.0, 1.0, 0.0])]
    )
    closed_at = fixed_clock.advance(HOUR)
    second = document(fixed_clock, content_hash="h2")

    new = store.put_document(second, [chunk(0, "added"), chunk(1, "same")])

    assert new.previous_doc_id == first.doc_id
    assert store.get_current_document("a.md") == second
    assert store.list_current_documents() == [second]
    history = store.document_history("a.md")
    assert [item.doc_id for item in history] == [first.doc_id, second.doc_id]
    assert [item.tx_to for item in history] == [closed_at, None]

    before = store.get_chunks(first.doc_id)
    assert [item.text for item in before] == ["same", "gone"]
    assert {item.tx_to for item in before} == {closed_at}
    assert [item.embedding for item in before] == [item.embedding for item in old.chunks]

    added, same = store.get_chunks(second.doc_id)
    assert new.carried == {same.chunk_id: old.chunks[0].chunk_id}
    assert same.embedding == [1.0, 0.0, 0.0]
    assert added.embedding is None
    assert added.tx_to is None and same.tx_to is None


def test_repeated_text_is_carried_one_to_one(store, fixed_clock):
    old = store.put_document(document(fixed_clock), [chunk(0, "x"), chunk(1, "x")])

    new = store.put_document(
        document(fixed_clock, content_hash="h2"), [chunk(0, "x"), chunk(1, "x"), chunk(2, "x")]
    )

    assert sorted(new.carried.values()) == sorted(item.chunk_id for item in old.chunks)
    assert len(new.carried) == 2


def test_close_document(store, fixed_clock):
    first = document(fixed_clock)
    store.put_document(first, [chunk(0, "one")])
    closed_at = fixed_clock.advance(HOUR)

    closed = store.close_document("a.md")

    assert closed == store.get_document(first.doc_id)
    assert closed.tx_to == closed_at
    assert store.get_current_document("a.md") is None
    assert store.get_chunks(first.doc_id)[0].tx_to == closed_at
    assert store.close_document("a.md") is None


def test_current_documents_can_be_filtered_by_source(store, fixed_clock):
    store.put_document(document(fixed_clock), [])

    assert len(store.list_current_documents("src_1")) == 1
    assert store.list_current_documents("src_2") == []


def test_rejected_write_changes_nothing(store, fixed_clock):
    first = document(fixed_clock)
    stored = store.put_document(first, [chunk(0, "one")]).chunks[0]
    fixed_clock.advance(HOUR)

    with pytest.raises(StoreError):
        store.put_document(document(fixed_clock), [chunk(0, "two"), stored])
    with pytest.raises(StoreError, match="length"):
        store.put_document(document(fixed_clock), [chunk(0, "two", [1.0])])
    fixed_clock.advance(-2 * HOUR)
    with pytest.raises(StoreError, match="before"):
        store.put_document(document(fixed_clock), [])

    assert store.document_history("a.md") == [first]
    assert store.get_chunks(first.doc_id) == [stored]


def test_parameters_are_not_interpreted_as_sql(store, fixed_clock):
    path = "x'; DROP TABLE documents; --.md"
    store.put_document(document(fixed_clock, path=path), [chunk(0, "'); --")])

    assert store.get_current_document(path).path == path


def test_meta(store):
    assert store.get_meta("embed_model_id") == "m"
    assert store.get_meta("embed_dim") == "3"
    assert store.get_meta("missing") is None
    store.set_meta("k", "1")
    store.set_meta("k", "2")
    assert store.get_meta("k") == "2"
    with pytest.raises(StoreError, match="read-only"):
        store.set_meta("embed_dim", "8")


def test_ingest_log(store, fixed_clock):
    first = IngestLogEntry(path="a.md", event="created", status="ok", at=fixed_clock.now())
    fixed_clock.advance(HOUR)
    second = IngestLogEntry(
        path="b.md", event="modified", status="error", detail="bad", at=fixed_clock.now()
    )
    store.log_ingest(first)
    store.log_ingest(second)

    assert store.list_ingest_log() == [second, first]
    assert store.list_ingest_log("a.md") == [first]
    assert store.list_ingest_log(limit=1) == [second]
    with pytest.raises(ValueError):
        store.list_ingest_log(limit=-1)


def test_gardener_runs_are_saved_then_updated(store, fixed_clock):
    run = GardenerRun(job="dedup", started_at=fixed_clock.now())
    store.save_gardener_run(run)
    assert store.list_gardener_runs() == [run]

    run.finished_at = fixed_clock.advance(HOUR)
    run.stats = {"merged": 2}
    run.error = "boom"
    store.save_gardener_run(run)

    assert store.list_gardener_runs("dedup") == [run]
    assert store.list_gardener_runs("decay") == []


def test_runs(store, fixed_clock):
    manifest = RunManifest(
        run_id="run_1",
        started_at=fixed_clock.now(),
        config_hash="abc",
        flags=AblationSettings(overwrite_only=True),
        model_ids={"extraction": "q"},
        seed=7,
    )
    store.add_run(manifest)

    assert store.get_run("run_1") == manifest
    assert store.get_run("run_2") is None


def test_concurrent_writes_from_two_threads(tmp_path, fixed_clock):
    errors = []
    start = threading.Barrier(2)
    count = 25

    def write(store, name):
        try:
            start.wait()
            for index in range(count):
                # Both threads version the same path as well as their own.
                for path in ("shared.md", f"{name}.md"):
                    store.put_document(document(fixed_clock, path=path), [chunk(0, str(index))])
                store.set_meta("last", name)
                store.list_current_documents()
        except Exception as error:  # surfaced on the main thread
            errors.append(error)

    with DuckDBStore(tmp_path / "db.duckdb", clock=fixed_clock, embed_dim=3) as store:
        threads = [threading.Thread(target=write, args=(store, name)) for name in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []
        assert len(store.document_history("shared.md")) == 2 * count
        assert len(store.list_current_documents()) == 3


def test_closed_store_raises(fixed_clock):
    store = DuckDBStore(":memory:", clock=fixed_clock)
    store.close()

    with pytest.raises(StoreError, match="closed"):
        store.get_meta("k")
