import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.config import Settings, load_settings
from agentmem.store.duckdb_store import DuckDBStore


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "usage: agentmem" in capsys.readouterr().out


def test_no_arguments_prints_help(capsys):
    assert main([]) == 0
    assert "usage: agentmem" in capsys.readouterr().out


def test_unknown_argument_is_a_usage_error():
    with pytest.raises(SystemExit) as exit_info:
        main(["--nope"])
    assert exit_info.value.code == 2


@pytest.mark.parametrize("command", [["init"], ["ingest", "."]])
def test_unknown_user_in_config_path_is_a_config_error(command, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["--config", "~no-such-user-x/a.toml", *command]) == 1
    error = capsys.readouterr().err
    assert "no such user" in error
    assert "RuntimeError" not in error


@pytest.mark.parametrize(
    "model_toml",
    [
        '[models.extraction]\napi_key_env = "HOME"\n',
        '[models.extraction]\nbase_url = "https://models.example.test/v1"\napi_key = "k"\n',
    ],
)
def test_implicit_untrusted_config_rejected_until_passed_with_flag(
    model_toml, project, capsys, monkeypatch
):
    from agentmem.llm import routing
    from agentmem.llm.fake import ScriptedLLM

    llm = ScriptedLLM({"claims": []})
    monkeypatch.setattr(routing, "OpenAICompatibleClient", lambda model, **_: llm)
    (project / "agentmem.toml").write_text('[embedding]\nprovider = "hashing"\n' + model_toml)
    note = project / "note.md"
    note.write_text("hello")

    assert main(["ingest", str(note)]) == 1
    assert "pass --config" in capsys.readouterr().err

    assert main(["--config", "agentmem.toml", "ingest", str(note)]) == 0
    assert "1 ingested" in capsys.readouterr().out


def test_init_rejects_untrusted_implicit_config_until_passed_with_flag(project, capsys):
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n[models.extraction]\napi_key_env = "HOME"\n'
    )
    assert main(["init"]) == 1
    assert "pass --config" in capsys.readouterr().err
    assert not (project / ".agentmem" / "memory.duckdb").exists()

    assert main(["--config", "agentmem.toml", "init"]) == 0
    assert (project / ".agentmem" / "memory.duckdb").is_file()


def test_unknown_user_in_db_flag_is_a_config_error(project, capsys):
    assert main(["--db", "~no-such-user-x/memory.duckdb", "ingest", "."]) == 1
    error = capsys.readouterr().err
    assert "no such user" in error
    assert "RuntimeError" not in error


@pytest.mark.parametrize(
    "models",
    [
        '[models.extraction]\nmodel = "m"\nbase_url = "ftp://models.example.test/v1"\n',
        '[models.extraction]\nmodel = "m"\nbase_url = "http://user:hunter2@localhost:1/v1"\n',
        '[models.extraction]\nmodel = "m"\napi_key_env = "sk-hunter2 not a name"\n',
        '[models.frontier]\nbase_url = "http://localhost:1/v1"\n',
    ],
)
def test_invalid_model_config_is_a_usage_error_without_secrets(tmp_path, capsys, models):
    config = tmp_path / "cfg.toml"
    config.write_text(models)
    assert main(["--config", str(config), "ingest", "."]) == 2
    assert "hunter2" not in capsys.readouterr().err


def test_version_exits_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("agentmem ")


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A working directory with a config that needs no model."""
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("AGENTMEM_"):
            monkeypatch.delenv(name)
    (tmp_path / "agentmem.toml").write_text('[embedding]\nprovider = "hashing"\n')
    return tmp_path


def test_init_creates_database_and_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert (tmp_path / ".agentmem" / "memory.duckdb").is_file()
    assert load_settings("agentmem.toml", env={}) == Settings()
    out = capsys.readouterr().out
    assert "created config" in out
    assert "created database" in out


def test_init_does_not_overwrite(project, capsys):
    config = project / "agentmem.toml"
    before = config.read_text()
    assert main(["init"]) == 0
    assert main(["init"]) == 0
    assert config.read_text() == before
    assert "kept existing database" in capsys.readouterr().out


def test_init_honours_config_and_db_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["--config", "conf/my.toml", "--db", 'data/a "b".duckdb', "init"]) == 0
    assert (tmp_path / 'data/a "b".duckdb').is_file()
    settings = load_settings("conf/my.toml", env={})
    assert str(settings.db_path) == 'data/a "b".duckdb'
    assert not (tmp_path / "agentmem.toml").exists()


def test_ingest_files_and_directories_reports_counts(project, capsys):
    (project / "notes").mkdir()
    (project / "notes" / "a.md").write_text("alpha")
    (project / "b.txt").write_text("beta")
    assert main(["ingest", "notes", "b.txt"]) == 0
    out = capsys.readouterr().out
    assert "notes: 1 ingested, 0 unchanged" in out
    assert "b.txt: 1 ingested" in out
    assert main(["-v", "ingest", "notes"]) == 0
    assert "0 ingested, 1 unchanged" in capsys.readouterr().out


def test_ingest_missing_path_is_a_runtime_error_and_others_continue(project, capsys):
    (project / "a.md").write_text("alpha")
    assert main(["ingest", "nope", "a.md"]) == 1
    captured = capsys.readouterr()
    assert "no such file or directory" in captured.err
    assert "a.md: 1 ingested" in captured.out


def test_ingest_unsupported_file_is_a_runtime_error(project, capsys):
    (project / "a.png").write_bytes(b"x")
    assert main(["ingest", "a.png"]) == 1
    assert "unsupported file type" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["ingest"], ["frobnicate"], ["init", "extra"]])
def test_usage_errors(argv):
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2


def test_invalid_config_is_a_runtime_error(project, capsys):
    (project / "agentmem.toml").write_text("nonsense = 1\n")
    assert main(["ingest", "."]) == 1
    assert "invalid configuration" in capsys.readouterr().err


@pytest.mark.integration
def test_database_in_use(project, capsys):
    assert main(["init"]) == 0
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import duckdb, sys; c = duckdb.connect('.agentmem/memory.duckdb'); "
            "print('ready', flush=True); sys.stdin.read()",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "ready"
        assert main(["ingest", "."]) == 1
        err = capsys.readouterr().err
        assert "database is in use by `agentmem serve`" in err
        assert main(["init"]) == 1
        err = capsys.readouterr().err
        assert "database is in use by `agentmem serve`" in err
    finally:
        holder.communicate(timeout=30)


def test_init_creates_migrated_database_and_respects_symlink_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("AGENTMEM_"):
            monkeypatch.delenv(name)

    target = tmp_path / "real.toml"
    target.write_text('[embedding]\nprovider = "hashing"\n')
    (tmp_path / "agentmem.toml").symlink_to(target)

    assert main(["init"]) == 0
    out = capsys.readouterr().out
    assert "kept existing config" in out
    assert target.read_text() == '[embedding]\nprovider = "hashing"\n'

    db_file = tmp_path / ".agentmem" / "memory.duckdb"
    assert db_file.is_file()
    with DuckDBStore(db_file) as store:
        assert store.get_meta("schema_version") is not None
        assert store.get_meta("embed_model_id") == "hashing-v1"


def test_init_db_flag_overrides_existing_config_without_modifying_it(project, capsys):
    config = project / "agentmem.toml"
    before = config.read_text()

    assert main(["--db", "custom/override.duckdb", "init"]) == 0
    out = capsys.readouterr().out
    assert "kept existing config" in out
    assert "created database" in out
    assert config.read_text() == before
    assert (project / "custom" / "override.duckdb").is_file()
    assert not (project / ".agentmem" / "memory.duckdb").exists()


def test_ingest_honours_config_and_db_flags(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("AGENTMEM_"):
            monkeypatch.delenv(name)

    cfg = tmp_path / "conf" / "custom.toml"
    cfg.parent.mkdir()
    cfg.write_text('[embedding]\nprovider = "hashing"\n')
    note = tmp_path / "note.md"
    note.write_text("hello world")

    assert main(["--config", str(cfg), "--db", "alt.duckdb", "ingest", str(note)]) == 0
    out = capsys.readouterr().out
    assert "1 ingested, 0 unchanged" in out
    assert (tmp_path / "alt.duckdb").is_file()
    assert not (tmp_path / ".agentmem" / "memory.duckdb").exists()
    with DuckDBStore(tmp_path / "alt.duckdb") as store:
        assert store.graph_stats().documents == 1


def test_ingest_missing_explicit_config_is_a_runtime_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["--config", "does-not-exist.toml", "ingest", "."]) == 1
    assert "cannot read config file" in capsys.readouterr().err


def test_ingest_directory_with_bad_and_good_files_reports_both(project, capsys):
    folder = project / "docs"
    folder.mkdir()
    (folder / "good.md").write_text("readable note")
    (folder / "bad.txt").write_bytes(b"\x00\x00\x00")

    assert main(["ingest", "docs"]) == 1
    captured = capsys.readouterr()
    assert "docs: 1 ingested, 0 unchanged, 1 skipped" in captured.out
    assert "bad.txt" in captured.err


def test_ingest_incremental_update_reports_reused_chunks(project, capsys):
    note = project / "doc.md"
    note.write_text("# One\n\nAlpha paragraph.\n\n# Two\n\nBeta paragraph.\n")
    assert main(["ingest", "doc.md"]) == 0
    first_out = capsys.readouterr().out
    assert "1 ingested" in first_out
    assert "chunks: 2 added, 0 reused" in first_out

    note.write_text("# One\n\nAlpha paragraph.\n\n# Two\n\nGamma paragraph.\n")
    assert main(["ingest", "doc.md"]) == 0
    second_out = capsys.readouterr().out
    assert "1 ingested" in second_out
    assert "chunks: 1 added, 1 reused" in second_out


def test_ingest_embedder_error_is_a_runtime_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("AGENTMEM_"):
            monkeypatch.delenv(name)
    monkeypatch.setitem(sys.modules, "fastembed", None)

    assert main(["init"]) == 0
    capsys.readouterr()
    (tmp_path / "note.md").write_text("hello")
    assert main(["ingest", "note.md"]) == 1
    assert "embed" in capsys.readouterr().err


def test_verbose_flag_sets_log_level_and_keeps_stdout_clean(project, capsys):
    root, package = logging.getLogger(), logging.getLogger("agentmem")
    handlers, level = root.handlers[:], package.level
    try:
        (project / "outside.md").write_text("secret")
        folder = project / "notes"
        folder.mkdir()
        (folder / "link.md").symlink_to(project / "outside.md")

        assert main(["-v", "ingest", "notes"]) == 0
        assert package.level == logging.INFO
        captured = capsys.readouterr()
        assert "skipping symbolic link" in captured.err
        assert "skipping symbolic link" not in captured.out

        assert main(["-vv", "ingest", "notes"]) == 0
        assert package.level == logging.DEBUG
    finally:
        root.handlers[:] = handlers
        package.setLevel(level)


def test_unexpected_runtime_exception_exits_one(project, monkeypatch, capsys):
    def boom(self, path, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr("agentmem.cli.MemoryEngine.ingest_path", boom)
    assert main(["ingest", "."]) == 1
    assert "RuntimeError: kaboom" in capsys.readouterr().err


@pytest.mark.integration
def test_cli_entrypoint_process_exit_codes(project):
    candidate = Path(sys.executable).with_name("agentmem")
    agentmem_bin = str(candidate) if candidate.is_file() else shutil.which("agentmem")
    assert agentmem_bin is not None

    ok = subprocess.run([agentmem_bin, "--help"], capture_output=True, text=True, check=False)
    assert ok.returncode == 0

    usage = subprocess.run([agentmem_bin, "ingest"], capture_output=True, text=True, check=False)
    assert usage.returncode == 2

    runtime = subprocess.run(
        [agentmem_bin, "--config", "missing.toml", "ingest", "."],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert runtime.returncode == 1
    assert "agentmem: error:" in runtime.stderr


# --- Entry points (F-16): exit code and output for every command and global flag ---------------


def test_help_lists_commands_and_global_flags(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for word in ("init", "ingest", "--version", "--verbose", "--config", "--db"):
        assert word in out


@pytest.mark.parametrize("command", ["init", "ingest"])
def test_subcommand_help_exits_zero(command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([command, "--help"])
    assert exit_info.value.code == 0
    assert f"usage: agentmem {command}" in capsys.readouterr().out


def test_version_prints_the_package_version_only(capsys):
    from agentmem import __version__

    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == f"agentmem {__version__}\n"
    assert captured.err == ""


def test_unknown_flag_exits_two_and_explains_on_stderr(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--no-such-flag"])
    assert exit_info.value.code == 2
    captured = capsys.readouterr()
    assert "unrecognized arguments: --no-such-flag" in captured.err
    assert captured.out == ""


def test_unknown_flag_after_a_command_exits_two(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["ingest", "--bogus", "x"])
    assert exit_info.value.code == 2
    assert "usage: agentmem" in capsys.readouterr().err


def test_verbose_init_exits_zero_and_prints_to_stdout(project, capsys):
    root, package = logging.getLogger(), logging.getLogger("agentmem")
    handlers, level = root.handlers[:], package.level
    try:
        assert main(["-v", "init"]) == 0
        assert package.level == logging.INFO
    finally:
        root.handlers[:] = handlers
        package.setLevel(level)
    out = capsys.readouterr().out
    assert "kept existing config" in out
    assert "created database" in out


def test_ingest_reports_each_path_and_exits_zero(project, capsys):
    (project / "a.md").write_text("alpha")
    assert main(["ingest", "a.md"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("a.md: 1 ingested, 0 unchanged, 0 skipped")
    assert captured.err == ""


_EXTRACTING_CONFIG = (
    '[embedding]\nprovider = "hashing"\n'
    '[models.extraction]\nbase_url = "http://localhost:9/v1"\nmodel = "m-x"\n'
)


def test_ingest_with_a_configured_model_writes_claims_with_provenance(project, monkeypatch):
    from agentmem.engine import MemoryEngine
    from agentmem.llm import routing
    from agentmem.llm.fake import ScriptedLLM

    text = "Alice lives in Paris."
    llm = ScriptedLLM(model_id="m-x")
    llm.queue(
        {
            "claims": [
                {
                    "subject": "Alice",
                    "subject_type": "person",
                    "predicate": "lives_in",
                    "object": "Paris",
                    "object_type": "place",
                    "temporal_anchor": None,
                    "confidence": 0.9,
                    "quote": text,
                }
            ]
        }
    )
    monkeypatch.setattr(routing, "OpenAICompatibleClient", lambda model, **_: llm)
    (project / "agentmem.toml").write_text(_EXTRACTING_CONFIG)
    (project / "a.md").write_text(text)
    assert main(["--config", "agentmem.toml", "ingest", "a.md"]) == 0
    assert llm.calls
    with MemoryEngine.open(load_settings("agentmem.toml", env={})) as engine:
        views = engine.current_state("Alice", "lives_in")
    assert [v.object for v in views] == ["Paris"]
    assert views[0].provenance


def test_ingest_without_a_model_exits_zero(project, capsys):
    (project / "a.md").write_text("Alice lives in Paris.")
    assert main(["ingest", "a.md"]) == 0
    assert "1 ingested" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["ingest", "watch"])
def test_unusable_model_config_exits_two(command, project, capsys):
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n[[sources]]\npath = "."\n'
        '[models.extraction]\nbase_url = "http://models.example.test/v1"\n'
        'api_key = "secret-key-value"\n'
    )
    (project / "a.md").write_text("x")
    argv = ["--config", "agentmem.toml", command] + (["a.md"] if command == "ingest" else [])
    assert main(argv) == 2
    error = capsys.readouterr().err
    assert "models.extraction" in error
    assert "secret-key-value" not in error


def test_tiered_mode_without_a_frontier_model_exits_two(project, capsys):
    (project / "a.md").write_text("x")
    assert main(["--tiering-mode", "tiered", "ingest", "a.md"]) == 2
    assert "large model" in capsys.readouterr().err


def test_ingest_skips_custom_config_inside_ingested_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("AGENTMEM_"):
            monkeypatch.delenv(name)

    notes = tmp_path / "notes"
    notes.mkdir()
    cfg = notes / "custom.toml"
    cfg.write_text('[embedding]\nprovider = "hashing"\n')
    note = notes / "note.md"
    note.write_text("Alice lives in Paris.")
    db = tmp_path / "db.duckdb"

    assert main(["--config", str(cfg), "--db", str(db), "ingest", str(notes)]) == 0
    out = capsys.readouterr().out
    assert "1 ingested, 0 unchanged" in out
    with DuckDBStore(db) as store:
        assert [doc.path for doc in store.list_current_documents()] == [str(note)]
