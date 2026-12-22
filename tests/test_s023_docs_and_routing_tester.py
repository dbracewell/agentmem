"""Acceptance tests for S-023: trust comments, docstrings and routing condition."""

from pathlib import Path

import pytest

from agentmem import config
from agentmem.config import ConfigError, load_settings
from agentmem.extract.schema import ExtractedClaim
from agentmem.llm.routing import build_router

EXAMPLE = Path(__file__).resolve().parents[1] / "agentmem.example.toml"


def _trust_header(text: str) -> str:
    return "\n".join(line for line in text.splitlines()[:10] if line.startswith("#"))


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(_trust_header(EXAMPLE.read_text(encoding="utf-8")), id="example-toml"),
        pytest.param(config.__doc__ or "", id="config-docstring"),
    ],
)
def test_trust_docs_name_all_four_rejected_implicit_settings(source: str) -> None:
    lower = source.lower()
    assert "api_key_env" in source
    assert "non-loopback" in lower
    assert "base_url" in source
    assert "with or without" in lower
    assert "models.*.extra_body" in source
    assert "embedding.cache_dir" in source


def test_extracted_claim_docstring_names_all_removed_character_classes() -> None:
    doc = (ExtractedClaim.__doc__ or "").lower()
    for word in ("control", "format", "separator", "tag"):
        assert word in doc


@pytest.mark.parametrize("mode", ["tiered", "frontier-only"])
def test_build_router_without_models_rejects_large_model_modes(mode: str) -> None:
    settings = load_settings(env={}, overrides={"ablation": {"tiering_mode": mode}})
    with pytest.raises(ConfigError, match="large model"):
        build_router(settings)


def test_build_router_tiered_with_only_frontier_builds_router() -> None:
    settings = load_settings(
        env={},
        overrides={
            "ablation": {"tiering_mode": "tiered"},
            "models": {"frontier": {"model": "large", "base_url": "http://localhost:1/frontier"}},
        },
    )
    router = build_router(settings)
    assert router is not None
    router.close()
