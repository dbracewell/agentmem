import os
from pathlib import Path

import pytest

from agentmem.ingest.loaders import LoadError, load_file

pytestmark = pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")


def test_directory_ingest_skips_symlinks_inside_and_outside(engine, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("outside secret")
    root = tmp_path / "root"
    root.mkdir()
    (root / "real.md").write_text("real note")
    (root / "inner.md").symlink_to(root / "real.md")
    (root / "outer.md").symlink_to(outside)

    report = engine.ingest_path(root)

    assert report.files_ingested == 1
    assert report.files_skipped == 2
    assert engine.document_paths() == [str(root / "real.md")]


def test_symlink_swapped_in_after_the_check_is_refused(tmp_path, monkeypatch):
    target = tmp_path / "target.md"
    target.write_text("secret")
    link = tmp_path / "note.md"
    link.symlink_to(target)
    if not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("platform has no O_NOFOLLOW")
    # load_file has no islink pre-check on this path (the watcher/engine do that
    # before calling), so nothing is patched: only O_NOFOLLOW refuses the link.
    with pytest.raises(LoadError) as info:
        load_file(link, follow_symlinks=False)
    assert info.value.reason == "symbolic link"


def test_import_survives_a_platform_without_emlink(monkeypatch):
    import errno
    import importlib

    from agentmem.ingest import loaders

    snapshot = dict(vars(loaders))
    monkeypatch.delattr(errno, "EMLINK", raising=False)
    try:
        reloaded = importlib.reload(loaders)
        assert errno.ELOOP in reloaded._SYMLINK_ERRNOS
        assert None not in reloaded._SYMLINK_ERRNOS
    finally:
        monkeypatch.undo()
        # A reload rebinds classes such as LoadError; put the originals back so
        # other modules and tests keep seeing the same objects.
        vars(loaders).clear()
        vars(loaders).update(snapshot)


def test_pipeline_reports_a_refused_symlink_as_skipped(engine, tmp_path):
    target = tmp_path / "target.md"
    target.write_text("secret")
    link = tmp_path / "note.md"
    link.symlink_to(target)
    report = engine._pipeline.ingest_file(link, follow_symlinks=False)
    assert report.files_skipped == 1
    assert report.files_ingested == 0


def test_explicit_symlink_path_still_loads_by_default(engine, tmp_path):
    target = tmp_path / "target.md"
    target.write_text("hello there")
    link = tmp_path / "note.md"
    link.symlink_to(target)
    assert load_file(link).text == "hello there"
    assert engine.ingest_path(link).files_ingested == 1


def test_watcher_style_call_refuses_symlink(engine, tmp_path):
    target = tmp_path / "target.md"
    target.write_text("hello there")
    link = tmp_path / "note.md"
    link.symlink_to(target)
    report = engine.ingest_path(link, follow_symlinks=False)
    assert report.files_skipped == 1
    assert engine.document_paths() == []


def test_without_o_nofollow_falls_back_to_the_pre_check(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    target = tmp_path / "target.md"
    target.write_text("secret")
    link = tmp_path / "note.md"
    link.symlink_to(target)
    with pytest.raises(LoadError, match="symbolic link"):
        load_file(link, follow_symlinks=False)
    # Regular files still load, and following is still allowed.
    assert load_file(target, follow_symlinks=False).text == "secret"
    assert load_file(link).text == "secret"


def test_size_limit_still_applies_when_not_following(tmp_path):
    big = tmp_path / "big.md"
    big.write_text("x" * 100)
    with pytest.raises(LoadError, match="larger than the limit"):
        load_file(big, max_bytes=10, follow_symlinks=False)


def test_refusal_carries_the_symlink_reason(tmp_path):
    # Without the O_NOFOLLOW branch in _read this becomes "cannot read file: ...", so the
    # exact reason proves the ELOOP error is classified as a symbolic link.
    target = tmp_path / "target.md"
    target.write_text("secret")
    link = tmp_path / "note.md"
    link.symlink_to(target)
    with pytest.raises(LoadError) as excinfo:
        load_file(link, follow_symlinks=False)
    assert excinfo.value.reason == "symbolic link"


def test_symlink_swapped_in_during_a_directory_scan_is_refused(engine, tmp_path, monkeypatch):
    # The U-37 race: the scan's symlink pre-check passes, and only the open can stop the swap.
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)
    if not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("platform has no O_NOFOLLOW")
    secret = tmp_path / "secret.md"
    secret.write_text("secret")
    root = tmp_path / "root"
    root.mkdir()
    (root / "note.md").symlink_to(secret)

    report = engine.ingest_path(root)

    assert report.files_ingested == 0
    assert report.files_skipped == 1
    assert engine.document_paths() == []
    assert [error.message for error in report.errors] == ["symbolic link"]
