"""Tester follow-up for S-022: garden validates --job before touching the database."""

from agentmem.cli import main
from agentmem.store.duckdb_store import DuckDBStore


def config(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('db_path = ":memory:"\n[embedding]\nprovider = "hashing"\n')
    return str(path)


def test_unknown_job_exits_2_before_anything_runs(tmp_path, capsys):
    db = str(tmp_path / "garden.db")
    assert (
        main(
            [
                "--config",
                config(tmp_path),
                "--db",
                db,
                "garden",
                "--job",
                "contradiction_sweep",
                "--job",
                "nope",
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert "nope" in err
    with DuckDBStore(db, embed_model_id="m", embed_dim=3) as store:
        assert store.list_gardener_runs() == []
