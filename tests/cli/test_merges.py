import re

import pytest

from agentmem.cli import main
from agentmem.clock import SystemClock
from agentmem.embed.hashing import HashingEmbedder
from agentmem.models import Entity
from agentmem.store.duckdb_store import DuckDBStore

EMBEDDER = HashingEmbedder()


@pytest.fixture
def config(tmp_path):
    db = tmp_path / "m.duckdb"
    path = tmp_path / "c.toml"
    path.write_text(f'db_path = "{db}"\n[embedding]\nprovider = "hashing"\n')
    with DuckDBStore(
        str(db), clock=SystemClock(), embed_model_id=EMBEDDER.model_id, embed_dim=EMBEDDER.dim
    ) as store:
        for name in ("Acme Corporation Ltd", "Acme Corporation Ltd."):
            now = SystemClock().now()
            vec = [float(x) for x in EMBEDDER.embed([name])[0]]
            store.add_entity(
                Entity(
                    name=name,
                    norm_name=name.lower(),
                    type="org",
                    embedding=vec,
                    created_at=now,
                    updated_at=now,
                )
            )
    return str(path)


def test_list_empty_exits_0(config, capsys):
    assert main(["--config", config, "merges", "list"]) == 0
    assert "no merges" in capsys.readouterr().out


def test_list_then_undo(config, capsys):
    assert main(["--config", config, "garden", "--job", "dedup"]) == 0
    capsys.readouterr()
    assert main(["--config", config, "merges", "list"]) == 0
    line = capsys.readouterr().out.strip()
    merge_id = line.split()[0]
    assert merge_id.startswith("mrg") and "winner=" in line and "losers=" in line
    assert "score=" in line and "reason=dedup" in line
    assert main(["--config", config, "merges", "undo", merge_id]) == 0
    assert "undid merge" in capsys.readouterr().out
    assert main(["--config", config, "merges", "list"]) == 0
    assert "undone=" in capsys.readouterr().out


def test_undo_unknown_id_exits_1(config, capsys):
    assert main(["--config", config, "merges", "undo", "mrg_nope"]) == 1
    assert "unknown merge mrg_nope" in capsys.readouterr().err


def test_undo_restores_the_entities(config, tmp_path, capsys):
    assert main(["--config", config, "garden", "--job", "dedup"]) == 0
    capsys.readouterr()
    assert main(["--config", config, "merges", "list"]) == 0
    out = capsys.readouterr().out.strip()
    merge_id = out.split()[0]
    winner = re.search(r"winner=(\S+)", out).group(1)
    loser = re.search(r"losers=(\S+)", out).group(1)
    assert main(["--config", config, "merges", "undo", merge_id]) == 0
    capsys.readouterr()
    with DuckDBStore(
        str(tmp_path / "m.duckdb"),
        clock=SystemClock(),
        embed_model_id=EMBEDDER.model_id,
        embed_dim=EMBEDDER.dim,
    ) as store:
        assert store.get_entity(loser).merged_into is None
        assert store.get_entity(winner).merged_into is None
        assert store.get_canonical_entity(loser).entity_id == loser
        [record] = store.list_merges()
        assert record.merge_id == merge_id and record.undone_at is not None


def test_undo_twice_exits_1(config, capsys):
    assert main(["--config", config, "garden", "--job", "dedup"]) == 0
    capsys.readouterr()
    assert main(["--config", config, "merges", "list"]) == 0
    merge_id = capsys.readouterr().out.split()[0]
    assert main(["--config", config, "merges", "undo", merge_id]) == 0
    capsys.readouterr()
    assert main(["--config", config, "merges", "undo", merge_id]) == 1
    assert "already undone" in capsys.readouterr().err


def test_disabled_gardener_runs_no_dedup(config, capsys):
    assert main(["--config", config, "--disable-gardener", "garden", "--job", "dedup"]) == 0
    capsys.readouterr()
    assert main(["--config", config, "merges", "list"]) == 0
    assert "no merges" in capsys.readouterr().out
