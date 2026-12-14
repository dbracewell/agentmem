-- Initial schema (architecture §3). All timestamps are UTC.

CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL);

CREATE TABLE sources (
    source_id TEXT PRIMARY KEY,
    root_path TEXT NOT NULL,
    kind TEXT NOT NULL,
    added_at TIMESTAMPTZ NOT NULL
);

-- One row per version of a file; the current version has tx_to IS NULL.
CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    mtime TIMESTAMPTZ NOT NULL,
    tx_from TIMESTAMPTZ NOT NULL,
    tx_to TIMESTAMPTZ,
    metadata JSON NOT NULL
);

CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    ord INTEGER NOT NULL,
    text TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    page INTEGER,
    heading TEXT,
    embedding FLOAT[${embed_dim}],
    tx_from TIMESTAMPTZ NOT NULL,
    tx_to TIMESTAMPTZ
);

CREATE TABLE entities (
    entity_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    norm_name TEXT NOT NULL,
    type TEXT NOT NULL,
    embedding FLOAT[${embed_dim}],
    canonical_id TEXT NOT NULL,
    merged_into TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE entity_aliases (
    entity_id TEXT NOT NULL,
    alias TEXT NOT NULL,
    norm_alias TEXT NOT NULL,
    source TEXT NOT NULL,
    added_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE claims (
    version_id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_entity_id TEXT,
    object_literal TEXT,
    object_norm TEXT NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL,
    valid_from_precision TEXT NOT NULL,
    valid_to TIMESTAMPTZ,
    tx_from TIMESTAMPTZ NOT NULL,
    tx_to TIMESTAMPTZ,
    status TEXT NOT NULL,
    confidence DOUBLE NOT NULL,
    ref_count INTEGER NOT NULL,
    last_referenced_at TIMESTAMPTZ,
    needs_review BOOLEAN NOT NULL DEFAULT false,
    consolidated BOOLEAN NOT NULL DEFAULT false,
    cause TEXT
);

CREATE TABLE claim_provenance (
    claim_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    start_offset INTEGER,
    end_offset INTEGER,
    quote TEXT,
    extractor_model TEXT NOT NULL,
    added_at TIMESTAMPTZ NOT NULL,
    live BOOLEAN NOT NULL
);

CREATE TABLE claim_links (
    from_claim_id TEXT NOT NULL,
    to_claim_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    tx_from TIMESTAMPTZ NOT NULL
);

CREATE TABLE merges (
    merge_id TEXT PRIMARY KEY,
    winner_id TEXT NOT NULL,
    loser_ids JSON NOT NULL,
    reason TEXT NOT NULL,
    score DOUBLE NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    undone_at TIMESTAMPTZ
);

CREATE TABLE communities (
    community_id TEXT PRIMARY KEY,
    level INTEGER NOT NULL,
    member_ids JSON NOT NULL,
    summary TEXT NOT NULL,
    summary_model TEXT NOT NULL,
    member_hash TEXT NOT NULL,
    embedding FLOAT[${embed_dim}],
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE gardener_runs (
    run_id TEXT PRIMARY KEY,
    job TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    stats JSON NOT NULL,
    error TEXT
);

CREATE TABLE ingest_log (
    id TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    event TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL,
    "at" TIMESTAMPTZ NOT NULL  -- quoted: reserved word
);

-- F-12: flags and config of each run.
CREATE TABLE runs (run_id TEXT PRIMARY KEY, started_at TIMESTAMPTZ NOT NULL, manifest JSON NOT NULL);
