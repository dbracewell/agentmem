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

    A model is configured when ``[models.extraction]`` or ``[models.frontier]`` is set, or the
    tiering mode asks for the large model. Without one, ingestion leaves chunks pending.
    Raises ``ConfigError`` when the configured models cannot be used.
    """
    models = settings.models
    configured = (
        "extraction" in models.model_fields_set
        or models.frontier is not None
        or settings.ablation.tiering_mode is not TieringMode.ALL_SMALL
    )
    if not configured:
        return None
    return ModelRouter.from_settings(settings)


def _no_large_model(mode: TieringMode) -> ConfigError:
    return ConfigError(
        f"tiering mode '{mode}' needs a large model: configure [models.frontier] "
        "or use tiering mode 'all-small'"
    )
