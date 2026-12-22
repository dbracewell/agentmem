from pathlib import Path

from agentmem.ingest.project import project_for_root, project_name

PY = '[project]\nname = "pyname"\n'
JS = '{"name": "jsname"}'
CARGO = '[package]\nname = "crate"\n'


def test_order_pyproject_package_cargo_readme() -> None:
    files = {
        "README.md": "# Readme\n",
        "Cargo.toml": CARGO,
        "package.json": JS,
        "pyproject.toml": PY,
    }
    assert project_name(files) == "pyname"
    del files["pyproject.toml"]
    assert project_name(files) == "jsname"
    del files["package.json"]
    assert project_name(files) == "crate"
    del files["Cargo.toml"]
    assert project_name(files) == "Readme"


def test_bad_files_are_ignored() -> None:
    files = {"pyproject.toml": "[project\n", "package.json": "{nope", "Cargo.toml": CARGO}
    assert project_name(files) == "crate"
    assert project_name({"pyproject.toml": "[project]\nname = 3\n"}) is None


def test_readme_variants() -> None:
    assert project_name({"README": "# Title\ntext"}) == "Title"
    assert project_name({"README.rst": "Title\n=====\n\ntext"}) == "Title"
    assert project_name({"README.md": "no heading"}) is None
    assert project_name({}) is None


def test_project_for_root_reads_at_most_64_kib(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(PY)
    assert project_for_root(tmp_path) == "pyname"
    (tmp_path / "pyproject.toml").write_text("# " + "x" * 70000 + "\n" + PY)
    (tmp_path / "README.md").write_text("# Fallback\n")
    assert project_for_root(tmp_path) == "Fallback"
    assert project_for_root(tmp_path / "missing") is None


def test_project_for_root_ignores_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "out.toml"
    outside.write_text(PY)
    root = tmp_path / "root"
    root.mkdir()
    (root / "pyproject.toml").symlink_to(outside)
    assert project_for_root(root) is None
