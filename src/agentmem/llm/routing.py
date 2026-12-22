"""Which model serves which kind of work, by tiering mode (F-9, ADR-0003).

===============  ==========  ========  =========
mode             extraction  gardener  synthesis
===============  ==========  ========  =========
``all-small``    small       small     small
``tiered``       small       small     large
``frontier-only``  large     large     large
===============  ==========  ========  =========

Each task class has its own small model (``models.<class>``); the large model is
``models.frontier``. Only the models the mode uses are needed or built.
"""

from collections.abc import Mapping
from enum import StrEnum
from typing import Self

import httpx

from agentmem.config import ConfigError, ModelSettings, Settings, TieringMode
from agentmem.llm.base import LLMClient, LLMError
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.llm.usage import Usage
from agentmem.netutil import is_loopback_host


class TaskClass(StrEnum):
    EXTRACTION = "extraction"
    GARDENER = "gardener"
    SYNTHESIS = "synthesis"


_LARGE_TASKS: dict[TieringMode, frozenset[TaskClass]] = {
    TieringMode.ALL_SMALL: frozenset(),
    TieringMode.TIERED: frozenset({TaskClass.SYNTHESIS}),
    TieringMode.FRONTIER_ONLY: frozenset(TaskClass),
}


class ModelRouter:
    """Hands out the ``LLMClient`` for a task class.

    ``small`` maps each task class to its own client and ``large`` is the frontier client. Clients
    the mode does not use are ignored; a missing one that it does use raises ``ConfigError``.
    """

    def __init__(
        self,
        mode: TieringMode = TieringMode.ALL_SMALL,
        *,
        small: Mapping[TaskClass, LLMClient] | None = None,
        large: LLMClient | None = None,
    ) -> None:
        self._mode = TieringMode(mode)
        small = small or {}
        self._clients: dict[TaskClass, LLMClient] = {}
        for task in TaskClass:
            if task in _LARGE_TASKS[self._mode]:
                if large is None:
                    raise _no_large_model(self._mode)
                self._clients[task] = large
            else:
                if task not in small:
                    raise ConfigError(
                        f"tiering mode '{self._mode}' needs a small model for {task}: "
                        f"configure [models.{task}]"
                    )
                self._clients[task] = small[task]

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        env: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> Self:
        """Build OpenAI-compatible clients for ``settings.ablation.tiering_mode``.

        ``env`` and ``transport`` are passed to each ``OpenAICompatibleClient``.
        """
        mode = settings.ablation.tiering_mode
        large_tasks = _LARGE_TASKS[mode]
        if large_tasks and settings.models.frontier is None:
            raise _no_large_model(mode)

        built: list[OpenAICompatibleClient] = []

        def build(section: str, model: ModelSettings) -> OpenAICompatibleClient:
            try:
                client = OpenAICompatibleClient(model, env=env, transport=transport)
            except LLMError as error:
                for other in built:
                    other.close()
                raise ConfigError(f"models.{section}: {error}") from None
            built.append(client)
            return client

        small = {
            task: build(task.value, getattr(settings.models, task.value))
            for task in TaskClass
            if task not in large_tasks
        }
        frontier = settings.models.frontier
        large = build("frontier", frontier) if large_tasks and frontier is not None else None
        return cls(mode, small=small, large=large)

    @property
    def mode(self) -> TieringMode:
        return self._mode

    def client(self, task: TaskClass) -> LLMClient:
        return self._clients[TaskClass(task)]

    def model_ids(self) -> dict[str, str]:
        """The model each task class uses, for ``RunManifest.model_ids``."""
        return {task.value: client.model_id for task, client in self._clients.items()}

    def usage(self) -> dict[str, Usage]:
        """What the client of each task class has used (zero for a client that does not count).

        Tasks that share a client (``frontier-only``) each report that client's totals, so sum
        over distinct clients, not over tasks.
        """
        result: dict[str, Usage] = {}
        for task, client in self._clients.items():
            usage = getattr(client, "usage", None)
            result[task.value] = Usage() if usage is None else usage()
        return result

    def close(self) -> None:
        """Close the clients in use that can be closed; a shared client is closed once."""
        for client in {id(client): client for client in self._clients.values()}.values():
            close = getattr(client, "close", None)
            if close is not None:
                close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def build_router(settings: Settings) -> ModelRouter | None:
    """The router for ``settings``, or ``None`` when no model endpoint is configured.

    A model is configured when ``[models.extraction]`` is set, or the tiering mode asks for the
    large model. ``[models.frontier]`` alone does not count under ``all-small``, which never
    uses it. Without one, ingestion leaves chunks pending.
    Raises ``ConfigError`` when the configured models cannot be used.
    """
    models = settings.models
    configured = "extraction" in models.model_fields_set or bool(
        _LARGE_TASKS[settings.ablation.tiering_mode]
    )
    if not configured:
        return None
    _require_key_for_remote(settings)
    return ModelRouter.from_settings(settings)


def _require_key_for_remote(settings: Settings) -> None:
    """Refuse a non-loopback endpoint without an API key in any section the mode builds.

    Document chunks go to the endpoint, so a remote one must be a deliberate, keyed choice.
    The message never echoes the URL.
    """
    large_tasks = _LARGE_TASKS[settings.ablation.tiering_mode]
    sections: list[tuple[str, ModelSettings | None]] = [
        (task.value, getattr(settings.models, task.value))
        for task in TaskClass
        if task not in large_tasks
    ]
    if large_tasks:
        sections.append(("frontier", settings.models.frontier))
    for name, model in sections:
        if model is None or is_loopback_host(httpx.URL(model.base_url).host):
            continue
        has_key = model.api_key_env is not None or (
            model.api_key is not None and bool(model.api_key.get_secret_value().strip())
        )
        if not has_key:
            raise ConfigError(
                f"models.{name}: a non-loopback base_url needs an API key (api_key or api_key_env)"
            )


def _no_large_model(mode: TieringMode) -> ConfigError:
    return ConfigError(
        f"tiering mode '{mode}' needs a large model: configure [models.frontier] "
        "or use tiering mode 'all-small'"
    )
