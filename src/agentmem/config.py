"""Settings for AgentMem (architecture §4.5).

``load_settings`` layers, from lowest to highest precedence: defaults, ``agentmem.toml``,
``AGENTMEM_*`` environment variables, explicit overrides. Tables merge key by key; any other
value (including the ``sources`` list) replaces the lower layer's value.

Environment variables name a key with ``__`` between levels, for example
``AGENTMEM_DB_PATH`` or ``AGENTMEM_MODELS__EXTRACTION__MODEL``. Values starting with ``[`` or
``{`` are read as JSON.
"""

import hashlib
import json
import os
import tomllib
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    model_validator,
)

from agentmem.models import SourceKind, UtcDatetime

DEFAULT_CONFIG_FILE = "agentmem.toml"
ENV_PREFIX = "AGENTMEM_"

UserPath = Annotated[Path, AfterValidator(lambda path: path.expanduser())]
Fraction = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveInt = Annotated[int, Field(gt=0)]
PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
NonEmptyStr = Annotated[str, Field(min_length=1)]


class ConfigError(ValueError):
    """The configuration could not be read or is invalid."""


class Section(BaseModel):
    # Inputs are hidden from errors so that a mistyped API key is never echoed.
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        validate_default=True,
        hide_input_in_errors=True,
    )


class SourceConfig(Section):
    path: UserPath
    kind: SourceKind | None = None
    """Restrict ingestion to one kind of file; ``None`` takes every supported type."""

    @model_validator(mode="after")
    def _is_a_file_kind(self) -> Self:
        if self.kind is SourceKind.OBSERVATION:
            raise ValueError("kind 'observation' is not a file source")
        return self


class EmbeddingSettings(Section):
    provider: Literal["fastembed", "hashing"] = "fastembed"
    model: NonEmptyStr = "BAAI/bge-small-en-v1.5"
    dim: PositiveInt = 384


class ModelSettings(Section):
    """One OpenAI-compatible endpoint."""

    base_url: NonEmptyStr = "http://localhost:8080/v1"
    model: NonEmptyStr = "qwen2.5-7b-instruct"
    api_key: SecretStr | None = None
    api_key_env: str | None = None
    """Name of an environment variable holding the key (used when ``api_key`` is unset)."""
    timeout_seconds: PositiveFloat = 60.0
    max_tokens: PositiveInt = 1024
    temperature: NonNegativeFloat = 0.0


class ModelsSettings(Section):
    extraction: ModelSettings = Field(default_factory=ModelSettings)
    gardener: ModelSettings = Field(default_factory=ModelSettings)
    synthesis: ModelSettings = Field(default_factory=ModelSettings)
    frontier: ModelSettings | None = None
    """The large model used by the ``tiered`` and ``frontier-only`` modes."""
    judge: ModelSettings = Field(default_factory=ModelSettings)
    """Grades benchmark answers (F-13); local by default."""


class IngestSettings(Section):
    max_file_bytes: PositiveInt = 10_000_000
    chunk_max_chars: PositiveInt = 1500
    chunk_overlap_chars: NonNegativeInt = 200
    debounce_seconds: NonNegativeFloat = 1.0

    @model_validator(mode="after")
    def _overlap_fits(self) -> Self:
        if self.chunk_overlap_chars >= self.chunk_max_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_max_chars")
        return self


class ExtractionSettings(Section):
    max_retries: NonNegativeInt = 2


class ResolverSettings(Section):
    lexical_threshold: Fraction = 0.85
    vector_threshold: Fraction = 0.88


class GardenerSettings(Section):
    interval_seconds: PositiveFloat = 300.0
    idle_seconds: NonNegativeFloat = 30.0
    batch_size: PositiveInt = 200
    dedup_threshold: Fraction = 0.9
    review_margin: Fraction = 0.1
    """Contradictions with confidences closer than this are flagged ``needs_review``."""


class DecaySettings(Section):
    enabled: bool = False
    half_life_days: PositiveFloat = 90.0
    archive_below: Fraction = 0.15


class TieringMode(StrEnum):
    ALL_SMALL = "all-small"
    TIERED = "tiered"
    FRONTIER_ONLY = "frontier-only"


class AblationSettings(Section):
    disable_gardener: bool = False
    overwrite_only: bool = False
    tiering_mode: TieringMode = TieringMode.ALL_SMALL


class Settings(Section):
    db_path: UserPath = Path(".agentmem/memory.duckdb")
    seed: int = 0
    max_observation_chars: PositiveInt = 20_000
    sources: list[SourceConfig] = Field(default_factory=list)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    models: ModelsSettings = Field(default_factory=ModelsSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    extraction: ExtractionSettings = Field(default_factory=ExtractionSettings)
    resolver: ResolverSettings = Field(default_factory=ResolverSettings)
    gardener: GardenerSettings = Field(default_factory=GardenerSettings)
    decay: DecaySettings = Field(default_factory=DecaySettings)
    ablation: AblationSettings = Field(default_factory=AblationSettings)

    def config_hash(self) -> str:
        """SHA-256 of the settings, without API keys, for run manifests."""
        keys = {"api_key"}
        models = {name: keys for name in ModelsSettings.model_fields}
        data = self.model_dump(mode="json", exclude={"models": models})
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class RunManifest(Section):
    """Which configuration a run used (F-12)."""

    run_id: str
    started_at: UtcDatetime
    config_hash: str
    flags: AblationSettings
    model_ids: dict[str, str] = Field(default_factory=dict)
    seed: int = 0
    git_sha: str | None = None


def load_settings(
    path: str | os.PathLike[str] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings; raise ``ConfigError`` on unreadable or invalid configuration.

    With no ``path``, ``./agentmem.toml`` is read if it exists; an explicit ``path`` must exist.
    ``overrides`` is nested like the TOML file, and its ``None`` values are ignored so unset
    command line flags can be passed through. ``env`` defaults to ``os.environ``.
    """
    data = _read_file(path)
    data = _merge(data, _from_env(os.environ if env is None else env))
    data = _merge(data, _drop_none(overrides or {}))
    try:
        return Settings.model_validate(data)
    except ValidationError as error:
        problems = [
            f"  {'.'.join(str(part) for part in item['loc']) or '(settings)'}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        ]
        raise ConfigError("invalid configuration:\n" + "\n".join(problems)) from None


def _read_file(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    file = Path(DEFAULT_CONFIG_FILE if path is None else path).expanduser()
    if path is None and not file.exists():
        return {}
    try:
        with file.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as error:
        raise ConfigError(f"cannot read config file {file}: {error.strerror}") from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"config file {file} is not valid TOML: {error}") from None


def _from_env(env: Mapping[str, str]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    # Sorted, so a whole-table variable is applied before the variables for its keys.
    for name in sorted(env):
        if not name.startswith(ENV_PREFIX):
            continue
        value: Any = env[name]
        if value.lstrip().startswith(("[", "{")):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as error:
                raise ConfigError(f"{name} is not valid JSON: {error}") from None
        for key in reversed(name.removeprefix(ENV_PREFIX).lower().split("__")):
            value = {key: value}
        data = _merge(data, value)
    return data


def _merge(base: Mapping[str, Any], top: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in top.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _drop_none(data: Mapping[str, Any]) -> dict[str, Any]:
    """Remove ``None`` values, and any table that only held ``None`` values."""
    kept: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, Mapping) and value:
            value = _drop_none(value) or None
        if value is not None:
            kept[key] = value
    return kept
