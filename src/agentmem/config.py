"""Settings for AgentMem (architecture §4.5).

``load_settings`` layers, from lowest to highest precedence: defaults, ``agentmem.toml``,
``AGENTMEM_*`` environment variables, explicit overrides. Tables merge key by key; any other
value (including the ``sources`` list) replaces the lower layer's value.

Environment variables name a key with ``__`` between levels, for example
``AGENTMEM_DB_PATH`` or ``AGENTMEM_MODELS__EXTRACTION__MODEL``. Values starting with ``[`` or
``{`` are read as JSON.

An ``agentmem.toml`` picked up from the working directory, without being named by the caller, is
untrusted (it may come with a cloned repository). It must not set:

- ``api_key_env``;
- any non-loopback ``base_url`` in a ``[models.*]`` table, with or without an API key;
- ``models.*.extra_body`` (extra request fields are sent to the endpoint);
- ``embedding.cache_dir``.
"""

import copy
import functools
import hashlib
import json
import os
import re
import subprocess
import tomllib
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import httpx
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from agentmem.ids import new_id
from agentmem.models import SourceKind, UtcDatetime
from agentmem.netutil import is_loopback_host

DEFAULT_CONFIG_FILE = "agentmem.toml"
ENV_PREFIX = "AGENTMEM_"
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigError(ValueError):
    """The configuration could not be read or is invalid."""


class SettingsValidationError(ConfigError):
    """The ``[models]`` settings failed validation (a usage error, exit 2)."""


def expand_user(path: Path) -> Path:
    """``Path.expanduser`` that raises ``ConfigError`` for an unknown ``~user``."""
    try:
        return path.expanduser()
    except RuntimeError:
        raise ConfigError(f"cannot expand '~' in {path}: no such user or home directory") from None


# The messages of these two validators never contain the value: it may hold a credential.
def _check_base_url(value: str) -> str:
    valid = value.isprintable() and not any(char.isspace() for char in value)
    userinfo = b""
    if valid:
        try:
            # The parser the client sends with, so both agree on what the host is.
            url = httpx.URL(value)
            valid = url.scheme in ("http", "https") and bool(url.host)
            valid = valid and (url.port is None or 1 <= url.port <= 65535)
            userinfo = url.userinfo
        except (httpx.InvalidURL, ValueError):
            valid = False
    if not valid:
        raise ValueError("must be an http or https URL with a host")
    if userinfo:
        raise ValueError("must not contain credentials; use api_key or api_key_env")
    return value


def _check_env_name(value: str) -> str:
    if not _ENV_NAME.fullmatch(value):
        raise ValueError("must be an environment variable name (letters, digits and '_')")
    return value


UserPath = Annotated[Path, AfterValidator(expand_user)]
BaseUrl = Annotated[str, AfterValidator(_check_base_url)]
EnvName = Annotated[str, AfterValidator(_check_env_name)]
Fraction = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveInt = Annotated[int, Field(gt=0)]
PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
NonEmptyStr = Annotated[str, Field(min_length=1)]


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
    project: Annotated[str, Field(min_length=1, max_length=100)] | None = None
    """Project name given to the extraction prompt (F-19); default: detected from the files."""

    @field_validator("project", mode="before")
    @classmethod
    def _strip_project(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _is_a_file_kind(self) -> Self:
        if self.kind is SourceKind.OBSERVATION:
            raise ValueError("kind 'observation' is not a file source")
        return self


def _reject_empty_path(value: Any) -> Any:
    if isinstance(value, str) and not value.strip():
        raise ValueError("must not be empty")
    return value


def _default_cache_dir() -> Path:
    return Path.home() / ".cache" / "agentmem"


class EmbeddingSettings(Section):
    provider: Literal["fastembed", "hashing"] = "fastembed"
    model: NonEmptyStr = "BAAI/bge-small-en-v1.5"
    dim: PositiveInt = 384
    cache_dir: Annotated[UserPath, BeforeValidator(_reject_empty_path)] = Field(
        default_factory=_default_cache_dir
    )
    """Where fastembed keeps downloaded models; created with owner-only permissions."""


class ModelSettings(Section):
    """One OpenAI-compatible endpoint."""

    base_url: BaseUrl = "http://localhost:8080/v1"
    model: NonEmptyStr = "qwen2.5-7b-instruct"
    api_key: SecretStr | None = None
    api_key_env: EnvName | None = None
    """Name of an environment variable holding the key (used when ``api_key`` is unset)."""
    timeout_seconds: PositiveFloat = 60.0
    max_tokens: PositiveInt = 1024
    temperature: NonNegativeFloat = 0.0
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    """The request field that carries ``max_tokens`` (some endpoints want the newer name)."""
    send_temperature: bool = True
    """``False`` leaves ``temperature`` out of the request."""
    rate_limit_retries: NonNegativeInt = 5
    """Retries after HTTP 429; ``0`` turns them off."""
    extra_body: dict[str, Any] = Field(default_factory=dict)
    """Extra JSON fields sent with every request (for example to turn thinking off)."""

    structured_output: Literal["off", "json_schema"] = "off"
    """``off`` sends requests as before. ``json_schema`` retries once with ``json_object`` when
    the server rejects the schema with HTTP 400 or 422."""

    @field_validator("extra_body")
    @classmethod
    def _check_extra_body(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = sorted(str(k) for k in value if str(k).strip().lower() in RESERVED_BODY_KEYS)
        if reserved:
            raise ValueError(f"must not set the reserved keys: {', '.join(map(repr, reserved))}")
        if _depth_exceeds(value, _MAX_EXTRA_BODY_DEPTH):
            raise ValueError(f"must be nested at most {_MAX_EXTRA_BODY_DEPTH} levels deep")
        try:
            size = len(json.dumps(value, allow_nan=False).encode("utf-8"))
        except (TypeError, ValueError):
            raise ValueError("must be JSON-serialisable") from None
        if size > _MAX_EXTRA_BODY_BYTES:
            raise ValueError(f"must be at most {_MAX_EXTRA_BODY_BYTES} bytes as JSON")
        return value


RESERVED_BODY_KEYS = frozenset(
    {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "response_format",
        "stream",
    }
)
_MAX_EXTRA_BODY_BYTES = 8 * 1024
_MAX_EXTRA_BODY_DEPTH = 32
_MAX_MERGE_DEPTH = 64
_INHERITING_TABLES = ("gardener", "synthesis", "judge", "frontier")
_CREDENTIAL_KEYS = ("api_key", "api_key_env")
# Settings that belong to one endpoint, like credentials.
_ENDPOINT_KEYS = (*_CREDENTIAL_KEYS, "extra_body", "max_tokens_field", "send_temperature")


def _depth_exceeds(value: Any, limit: int) -> bool:
    """True if ``value`` nests dicts or lists deeper than ``limit`` (iterative)."""
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, Mapping):
            children: Any = item.values()
        elif isinstance(item, list | tuple):
            children = item
        else:
            continue
        if depth > limit:
            return True
        stack.extend((child, depth + 1) for child in children)
    return False


def _inherit(base: Mapping[str, Any], own: Mapping[str, Any]) -> dict[str, Any]:
    """``own`` over ``base``; endpoint-specific keys are not sent to a different ``base_url``."""
    if "base_url" in own and own["base_url"] != base.get("base_url"):
        base = {k: v for k, v in base.items() if k not in _ENDPOINT_KEYS}
    _check_inherited_depth(base)
    return _merge(copy.deepcopy(dict(base)), own)


def _check_inherited_depth(table: Mapping[str, Any]) -> None:
    """Refuse a table too deep to copy safely (before ``extra_body`` itself is validated)."""
    if _depth_exceeds(table, _MAX_EXTRA_BODY_DEPTH + 4):
        raise ValueError("model settings are nested too deeply")


class ModelsSettings(Section):
    @model_validator(mode="before")
    @classmethod
    def _inherit_from_extraction(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        extraction = data.get("extraction")
        if not isinstance(extraction, Mapping):
            return data
        _check_inherited_depth(extraction)
        merged = dict(data)
        for name in _INHERITING_TABLES:
            own = data.get(name)
            if own is None and name not in data:
                if name != "frontier":
                    merged[name] = copy.deepcopy(dict(extraction))
            elif isinstance(own, Mapping):
                # frontier names its own model: the small one must not stand in for it.
                if name != "frontier" or "model" in own:
                    merged[name] = _inherit(extraction, own)
        return merged

    extraction: ModelSettings = Field(default_factory=ModelSettings)
    gardener: ModelSettings = Field(default_factory=ModelSettings)
    synthesis: ModelSettings = Field(default_factory=ModelSettings)
    frontier: ModelSettings | None = None
    """The large model used by the ``tiered`` and ``frontier-only`` modes."""
    judge: ModelSettings = Field(default_factory=ModelSettings)
    """Grades benchmark answers (F-13); local by default."""

    @field_validator("frontier")
    @classmethod
    def _frontier_names_its_model(cls, value: ModelSettings | None) -> ModelSettings | None:
        # The default is a small model, which must not silently stand in for the large one.
        if value is not None and "model" not in value.model_fields_set:
            raise ValueError("'model' is required")
        return value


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
    type_aliases: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    """Maps an entity type to the one it counts as (``organization = "org"``), applied after
    ``type_key``, so synonymous types are compatible. Empty by default."""


class GardenerSettings(Section):
    interval_seconds: PositiveFloat = 300.0
    idle_seconds: NonNegativeFloat = 30.0
    batch_size: PositiveInt = 200
    dedup_threshold: Fraction = 0.9
    dedup_lexical_threshold: Fraction = 0.6
    """Names must also share this much (trigram Jaccard) for the dedup job to merge them."""
    review_margin: Fraction = 0.1
    """Contradictions with confidences closer than this are flagged ``needs_review``."""


class DecaySettings(Section):
    enabled: bool = False
    half_life_days: PositiveFloat = 90.0
    archive_below: Fraction = 0.15


class EvalSettings(Section):
    """Which memory system ``agentmem eval`` benchmarks (F-13)."""

    system: Literal["vector_rag", "agentmem"] = "vector_rag"
    diagnose: bool = True
    """Report why each item was missed (ADR-0014); a store scan per item, no model call."""
    top_k: Annotated[int, Field(ge=1, le=100)] | None = None
    """Retrieval depth of every system (ADR-0019); unset keeps each system's own default."""
    judge_token_limit: PositiveInt | None = None
    """Total tokens a judge on another machine may use, over all runs (ADR-0017 §4)."""


class TieringMode(StrEnum):
    ALL_SMALL = "all-small"
    TIERED = "tiered"
    FRONTIER_ONLY = "frontier-only"


class AblationSettings(Section):
    disable_gardener: bool = False
    overwrite_only: bool = False
    tiering_mode: TieringMode = TieringMode.ALL_SMALL
    source_fallback: Literal["auto", "always", "off"] = "auto"
    """Whether the answer step also sees source passages (ADR-0012)."""


class QuerySettings(Section):
    fallback_min_claim_score: Fraction = 0.6
    """In ``auto`` mode, passages are added when no claim scores at least this."""
    fallback_max_passages: Annotated[int, Field(ge=1, le=20)] = 5
    passage_max_chars: PositiveInt = 800
    """Each source passage shown to the answer model is cut to this length."""
    context_max_chars: PositiveInt | None = None
    """Cap on the evidence text of one answer call (ADR-0019); unset means no cap."""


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
    query: QuerySettings = Field(default_factory=QuerySettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)

    _config_path: Path | None = PrivateAttr(default=None)

    @property
    def config_path(self) -> Path | None:
        """The resolved path of the config file that was loaded, if any (not serialised)."""
        return self._config_path

    def __eq__(self, other: object) -> bool:
        # Where the settings were loaded from is not part of their value.
        if not isinstance(other, Settings):
            return NotImplemented
        return self.model_dump() == other.model_dump()

    @model_validator(mode="after")
    def _cache_outside_sources(self) -> Self:
        cache = self.embedding.cache_dir.resolve()
        for source in self.sources:
            root = source.path.resolve()
            if cache == root or root in cache.parents:
                raise ValueError(
                    f"embedding.cache_dir must not be inside the ingested source {source.path}"
                )
            if root == cache or cache in root.parents:
                raise ValueError(
                    f"source {source.path} must not be inside embedding.cache_dir {cache}"
                )
        return self

    def config_hash(self) -> str:
        """SHA-256 of the settings, without API keys, for run manifests."""
        keys = {"api_key"}
        models = {name: keys for name in ModelsSettings.model_fields}
        # cache_dir is machine-specific and does not change results.
        data = self.model_dump(mode="json", exclude={"models": models, "embedding": {"cache_dir"}})
        return _hash_settings(data)

    def answer_config_hash(self) -> str:
        """``config_hash`` without what only concerns the judge (ADR-0016 §4).

        Two runs with one value answer questions in the same way, so one can resume the other.
        """
        models: dict[str, Any] = {name: {"api_key"} for name in ModelsSettings.model_fields}
        models["judge"] = True
        exclude: dict[str, Any] = {
            "models": models,
            "embedding": {"cache_dir"},
            "eval": {"judge_token_limit"},
        }
        return _hash_settings(self.model_dump(mode="json", exclude=exclude))


def _hash_settings(data: Mapping[str, Any]) -> str:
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


@functools.lru_cache(maxsize=8)
def _git_sha_in(cwd: str) -> str:
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git is looked up on PATH
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return "unknown"
    sha = done.stdout.strip()
    if done.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40,64}", sha):
        return "unknown"
    return sha


def git_sha() -> str:
    """The commit of the working directory's repository, or ``unknown``; read once per directory."""
    try:
        cwd = os.getcwd()
    except OSError:
        return "unknown"
    return _git_sha_in(cwd)


def git_dirty() -> bool | None:
    """Whether the working directory's repository has uncommitted changes; ``None`` if unknown.

    Ignored files do not count. Read on every call.
    """
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, no shell
            # No fsmonitor hook from the repository's own config, and no index refresh.
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "status", "--porcelain"],  # noqa: S607 - git is looked up on PATH
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(done.stdout.strip()) if done.returncode == 0 else None


def model_ids(settings: Settings, resolved: Mapping[str, str] | None = None) -> dict[str, str]:
    """Model ids and base URL hosts (never keys) for a manifest.

    ``resolved`` is the router's task class → model id map; without it the configured models of
    each section are listed.
    """
    ids: dict[str, str] = {"embedding": f"{settings.embedding.provider}:{settings.embedding.model}"}
    sections = {
        name: getattr(settings.models, name)
        for name in ModelsSettings.model_fields
        if getattr(settings.models, name) is not None
    }
    for name, model in sections.items():
        ids[name] = model.model
        ids[f"{name}_host"] = httpx.URL(model.base_url).host
    for task, model_id in (resolved or {}).items():
        ids[f"task:{task}"] = model_id
    return ids


def model_endpoints(settings: Settings) -> dict[str, dict[str, Any]]:
    """Where each task's model runs, for manifests and the eval banner.

    Only the host (with its port, if any), model, timeout, max_tokens, the request-shape
    settings (``max_tokens_field``, ``send_temperature``) and the *names* of the ``extra_body``
    keys: never keys, user info, paths, queries or extra_body values.
    """
    tasks: dict[str, ModelSettings] = {
        name: getattr(settings.models, name) for name in ("extraction", "gardener", "synthesis")
    }
    tasks["judge"] = settings.models.judge
    if settings.models.frontier is not None:
        tasks["frontier"] = settings.models.frontier
    result: dict[str, dict[str, Any]] = {}
    for task, model in tasks.items():
        url = httpx.URL(model.base_url)
        host = url.host
        if ":" in host:
            host = f"[{host}]"
        if url.port is not None:
            host = f"{host}:{url.port}"
        result[task] = {
            "host": host,
            "model": model.model,
            "timeout_seconds": model.timeout_seconds,
            "max_tokens": model.max_tokens,
            "max_tokens_field": model.max_tokens_field,
            "send_temperature": model.send_temperature,
            "extra_body_keys": sorted(model.extra_body),
        }
    return result


def build_manifest(
    settings: Settings,
    *,
    started_at: UtcDatetime,
    resolved_models: Mapping[str, str] | None = None,
    run_id: str | None = None,
) -> RunManifest:
    """The manifest of a run with ``settings`` (no secret values)."""
    return RunManifest(
        run_id=run_id or new_id("run"),
        started_at=started_at,
        config_hash=settings.config_hash(),
        flags=settings.ablation,
        model_ids=model_ids(settings, resolved_models),
        seed=settings.seed,
        git_sha=git_sha(),
    )


def manifest_dict(
    settings: Settings, resolved_models: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """The manifest fields that identify a configuration, for the eval harness."""
    return {
        "config_hash": settings.config_hash(),
        "flags": settings.ablation.model_dump(mode="json"),
        "model_ids": model_ids(settings, resolved_models),
        "seed": settings.seed,
        "git_sha": git_sha(),
    }


def load_settings(
    path: str | os.PathLike[str] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings; raise ``ConfigError`` on unreadable or invalid configuration.

    With no ``path``, ``./agentmem.toml`` is read if it exists, as an untrusted file (see the
    module docstring); an explicit ``path`` must exist and is trusted.
    ``overrides`` is nested like the TOML file, and its ``None`` values are ignored so unset
    command line flags can be passed through. ``env`` defaults to ``os.environ``.
    """
    file_data = _read_file(path)
    above = _merge(_from_env(os.environ if env is None else env), _drop_none(overrides or {}))
    try:
        settings = Settings.model_validate(_merge(file_data, above))
    except ValidationError as error:
        items = error.errors(include_input=False, include_url=False)
        problems = [
            f"  {'.'.join(str(part) for part in item['loc']) or '(settings)'}: {item['msg']}"
            for item in items
        ]
        message = "invalid configuration:\n" + "\n".join(problems)
        if all(item["loc"][:1] == ("models",) for item in items):
            # Only model settings are a usage error (exit 2); other invalid settings stay exit 1.
            raise SettingsValidationError(message) from None
        raise ConfigError(message) from None
    if path is None:
        _check_implicit_file(file_data, above, settings)
    loaded = expand_user(Path(DEFAULT_CONFIG_FILE if path is None else path))
    if path is not None or loaded.exists():
        settings._config_path = loaded.resolve()
    return settings


def _check_implicit_file(
    file_data: Mapping[str, Any], above: Mapping[str, Any], settings: Settings
) -> None:
    """Reject an untrusted file that could make AgentMem send a secret somewhere.

    ``above`` holds the layers over the file, and ``settings`` the validated result.
    """
    problems = []
    if "cache_dir" in _table(file_data, "embedding") and "cache_dir" not in _table(
        above, "embedding"
    ):
        problems.append("  embedding.cache_dir is set")
    # Validation only saw the merged data: a higher layer may have replaced or nulled any
    # table, so the file's own values need not have the expected types.
    for name, table in _table(file_data, "models").items():
        if not isinstance(table, Mapping):
            continue
        if "api_key_env" in table:
            problems.append(f"  models.{name}.api_key_env is set")
        if "extra_body" in table:
            problems.append(f"  models.{name}.extra_body is set")
        model: ModelSettings | None = getattr(settings.models, name, None)
        replaced = "base_url" in _table(_table(above, "models"), name)
        if model is None or "base_url" not in table or replaced:
            continue
        if not _is_loopback(model.base_url):
            problems.append(f"  models.{name}.base_url is not loopback")
    if problems:
        message = (
            f"./{DEFAULT_CONFIG_FILE} was picked up from the working directory and is not "
            "trusted:\n" + "\n".join(problems) + "\n"
            f"If you trust this file, pass --config {DEFAULT_CONFIG_FILE}"
        )
        # Untrusted model settings are a usage error (exit 2), like invalid [models] values.
        if any(".extra_body is set" in p for p in problems):
            raise SettingsValidationError(message)
        raise ConfigError(message)


def _table(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """``data[key]`` if it is a table, else an empty one."""
    value = data.get(key)
    return value if isinstance(value, Mapping) else {}


def _is_loopback(base_url: str) -> bool:
    return is_loopback_host(httpx.URL(base_url).host)


def _read_file(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    file = expand_user(Path(DEFAULT_CONFIG_FILE if path is None else path))
    if path is None and not file.exists():
        return {}
    try:
        with file.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as error:
        raise ConfigError(f"cannot read config file {file}: {error.strerror}") from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"config file {file} is not valid TOML: {error}") from None
    except RecursionError:
        raise ConfigError(f"config file {file} is nested too deeply") from None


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
            except RecursionError:
                raise ConfigError(f"{name} is nested too deeply") from None
        for key in reversed(name.removeprefix(ENV_PREFIX).lower().split("__")):
            value = {key: value}
        data = _merge(data, value)
    return data


def _merge(base: Mapping[str, Any], top: Mapping[str, Any], _depth: int = 0) -> dict[str, Any]:
    if _depth > _MAX_MERGE_DEPTH:
        raise ConfigError("settings are nested too deeply")
    merged = dict(base)
    for key, value in top.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _merge(merged[key], value, _depth + 1)
        else:
            merged[key] = value
    return merged


def _drop_none(data: Mapping[str, Any], _depth: int = 0) -> dict[str, Any]:
    """Remove ``None`` values, and any table that only held ``None`` values."""
    if _depth > _MAX_MERGE_DEPTH:
        raise ConfigError("settings are nested too deeply")
    kept: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, Mapping) and value:
            value = _drop_none(value, _depth + 1) or None
        if value is not None:
            kept[key] = value
    return kept
