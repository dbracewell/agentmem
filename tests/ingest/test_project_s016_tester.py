"""S-016: independent tester acceptance tests for project-name detection."""

from pathlib import Path

from agentmem.ingest.project import MAX_FILE_BYTES, project_for_root, project_name


def test_blank_and_wrong_typed_manifests_fall_through() -> None:
    files = {
        "pyproject.toml": '[project]\nname = "   "\n',
        "package.json": '["not", "an", "object"]',
        "Cargo.toml": '[package]\nname = "  crate-name  "\n',
    }
    assert project_name(files) == "crate-name"
    assert project_name({"package.json": "123"}) is None
    assert project_name({"pyproject.toml": 'project = "not-a-table"\n'}) is None
    assert project_name({"Cargo.toml": '[other]\nname = "wrong"\n'}) is None
    assert project_name({"README.md": "# Title ##\n"}) == "Title"
    assert project_name({"README.md": "#   \n# Real\n"}) == "Real"


def test_readme_preference_order() -> None:
    assert (
        project_name(
            {
                "README.md": "# Md\n",
                "README": "# Plain\n",
                "README.rst": "Rst\n===\n",
            }
        )
        == "Md"
    )
    assert project_name({"README": "# Plain\n", "README.rst": "Rst\n===\n"}) == "Plain"


def test_project_for_root_64_kib_limit_and_edge_cases(tmp_path: Path) -> None:
    # Name within the first 64 KiB survives trailing content beyond 64 KiB.
    header = '[project]\nname = "early"\n'
    (tmp_path / "pyproject.toml").write_bytes(
        header.encode() + b"# " + b"x" * (MAX_FILE_BYTES + 1024)
    )
    assert project_for_root(tmp_path) == "early"

    # Name starting past 64 KiB is not read, so it falls back to Cargo.toml.
    (tmp_path / "pyproject.toml").write_bytes(
        b"# " + b"x" * MAX_FILE_BYTES + b"\n" + header.encode()
    )
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "cargo-fallback"\n')
    assert project_for_root(tmp_path) == "cargo-fallback"

    # Directory named pyproject.toml and invalid UTF-8 bytes are handled safely.
    root2 = tmp_path / "root2"
    root2.mkdir()
    (root2 / "pyproject.toml").mkdir()
    (root2 / "README.md").write_bytes(b"# Bad\xffUtf8\n")
    assert project_for_root(root2) == "Bad\ufffdUtf8"

    # Root pointing to a regular file returns None.
    plain_file = tmp_path / "file.txt"
    plain_file.write_text("hi")
    assert project_for_root(plain_file) is None
