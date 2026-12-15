"""Check that a built wheel contains the package data AgentMem loads at run time.

Usage: python scripts/check_wheel.py [--source DIR] WHEEL

Exits 0 when ``agentmem/extract/predicates.toml`` and every ``migrations/*.sql`` that exists
under the source package are in the wheel, and 1 otherwise (2 for bad usage).
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

PREDICATES = "agentmem/extract/predicates.toml"
MIGRATIONS_PREFIX = "agentmem/store/migrations/"
DEFAULT_SOURCE = Path(__file__).resolve().parent.parent / "src" / "agentmem"


def expected_files(source: Path) -> list[str]:
    """Package data paths the wheel must hold, from the source package."""
    migrations = sorted(p.name for p in (source / "store" / "migrations").glob("*.sql"))
    return [PREDICATES, *(MIGRATIONS_PREFIX + name for name in migrations)]


def missing_files(wheel: Path, source: Path = DEFAULT_SOURCE) -> list[str]:
    """Names of expected package data files that the wheel lacks."""
    expected = expected_files(source)
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    missing = [name for name in expected if name not in names]
    if not any(name.startswith(MIGRATIONS_PREFIX) and name.endswith(".sql") for name in expected):
        missing.append(MIGRATIONS_PREFIX + "*.sql")
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args(argv)
    try:
        missing = missing_files(args.wheel, args.source)
    except (OSError, zipfile.BadZipFile) as exc:
        print(f"check_wheel: cannot read {args.wheel}: {exc}", file=sys.stderr)
        return 1
    if missing:
        for name in missing:
            print(f"check_wheel: missing from wheel: {name}", file=sys.stderr)
        return 1
    print(f"check_wheel: {args.wheel} has all package data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
