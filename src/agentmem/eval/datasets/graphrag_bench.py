"""GraphRAG-Bench: questions over a fixed medical text and a set of novels.

``load`` reads a directory laid out like the ``Datasets`` folder of the published dataset::

    Corpus/<subset>.json              {"corpus_name", "context"}, or an array of them
    Questions/<subset>_questions.json  array of {"id", "source", "question", "answer",
                                                 "question_type", ...}

A question's ``source`` names the corpus that answers it. Other fields are ignored. The corpus
does not change over time, so every input has the same time and no question tests an update.

``download`` fetches the files into ``eval/data/`` (gitignored); they are never committed.
"""

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from agentmem.eval.datasets.errors import DatasetError, clean, describe, read_text
from agentmem.eval.types import BenchInput, BenchItem
from agentmem.models import QueryType

SUBSETS = ("medical", "novel")
BASE_URL = "https://huggingface.co/datasets/GraphRAG-Bench/GraphRAG-Bench/resolve/main/Datasets"
DATA_DIR = Path("eval") / "data"
CORPUS_TIME = datetime(2000, 1, 1, tzinfo=UTC)
"""A stand-in time: the dataset has none."""
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
SHA256: dict[str, str] = {
    "Corpus/medical.json": "12eff34c994dcf101f83968c832bce15dab3c19176da855706f8c9b5cc208758",
    "Corpus/novel.json": "0e79a0dae5a420e8ee0ecffb04f7ddf8d441a4d868fbbe5a011baa2196b9702f",
    "Questions/medical_questions.json": (
        "9af76a619e24d84f5509ba10274fbba465e901140a34c4429821f68686f0277b"
    ),
    "Questions/novel_questions.json": (
        "90214823709fc5ff5858e1688c4efd56d64995ebbbcc70f6ab9e8953cc7dc43f"
    ),
}
"""Pinned SHA-256 per file name (e.g. ``Corpus/medical.json``), from the verified local files."""
_MAX_REDIRECTS = 5
_NETWORK_HINT = "check the network connection and try again, or download the file by hand"

_QUERY_TYPES = {
    "Fact Retrieval": QueryType.FACTUAL,
    "Complex Reasoning": QueryType.HYBRID,
    "Contextual Summarize": QueryType.GLOBAL,
    "Creative Generation": QueryType.GLOBAL,
}


class _Corpus(BaseModel):
    corpus_name: str = Field(min_length=1)
    context: str = Field(min_length=1)


class _Question(BaseModel):
    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    question_type: str


def load(path: str | Path, limit: int | None = None) -> Iterator[BenchItem]:
    """Yield at most ``limit`` questions from the dataset directory ``path``.

    Subsets are read in name order and questions in file order. A missing file or a malformed
    entry raises ``DatasetError`` when it is reached.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")
    directory = Path(path)
    question_files = sorted((directory / "Questions").glob("*_questions.json"))
    if not question_files:
        raise DatasetError(directory, "no Questions/*_questions.json files")
    seen: set[str] = set()
    for questions_path in question_files:
        if limit is not None and len(seen) >= limit:
            return
        subset = questions_path.name.removesuffix("_questions.json")
        corpora = _corpora(directory / "Corpus" / f"{subset}.json")
        entries = _read_json(questions_path)
        if not isinstance(entries, list):
            raise DatasetError(questions_path, "expected a JSON array of questions")
        for index, data in enumerate(entries):
            if limit is not None and len(seen) >= limit:
                return
            item = _item(questions_path, subset, index, data, corpora)
            if item.item_id in seen:
                # The published novel file reuses an id for two different questions, so keep
                # both and make the later one unique by its position in its file.
                item = item.model_copy(update={"item_id": f"{item.item_id}#{subset}-{index}"})
                if item.item_id in seen:
                    raise DatasetError(questions_path, "duplicate id", entry=item.item_id)
            seen.add(item.item_id)
            yield item


def _read_json(path: Path) -> Any:
    try:
        return json.loads(read_text(path))
    except json.JSONDecodeError as error:
        raise DatasetError(path, f"invalid JSON: {error.msg}", line=error.lineno) from error


def _entry_name(index: int, data: object, key: str) -> str:
    name = data.get(key) if isinstance(data, dict) else None
    return name if isinstance(name, str) and name else f"#{index}"


def _corpora(path: Path) -> dict[str, BenchInput]:
    data = _read_json(path)
    corpora: dict[str, BenchInput] = {}
    for index, entry in enumerate(data if isinstance(data, list) else [data]):
        name = _entry_name(index, entry, "corpus_name")
        try:
            corpus = _Corpus.model_validate(entry)
        except ValidationError as error:
            raise DatasetError(path, describe(error), entry=name) from error
        if corpus.corpus_name in corpora:
            raise DatasetError(path, "duplicate corpus_name", entry=name)
        corpora[corpus.corpus_name] = BenchInput(
            text=corpus.context, at=CORPUS_TIME, source=corpus.corpus_name
        )
    return corpora


def _item(
    path: Path, subset: str, index: int, data: object, corpora: dict[str, BenchInput]
) -> BenchItem:
    name = _entry_name(index, data, "id")
    try:
        question = _Question.model_validate(data)
    except ValidationError as error:
        raise DatasetError(path, describe(error), entry=name) from error
    if question.source not in corpora:
        raise DatasetError(path, f"unknown source {question.source!r}", entry=name)
    if question.question_type not in _QUERY_TYPES:
        raise DatasetError(path, f"unknown question_type {question.question_type!r}", entry=name)
    return BenchItem(
        item_id=question.id,
        inputs=(corpora[question.source],),
        question=question.question,
        gold_answer=question.answer,
        query_type=_QUERY_TYPES[question.question_type],
        group=f"{subset}/{question.source}",
        category=question.question_type,
    )


def download(
    root: str | Path = ".",
    subsets: Sequence[str] = SUBSETS,
    *,
    client: httpx.Client | None = None,
) -> Path:
    """Fetch ``subsets`` into ``<root>/eval/data/graphrag_bench`` and return that directory.

    ``root`` is the project directory. Existing files are replaced, each only once its
    download is complete.
    """
    unknown = sorted(set(subsets) - set(SUBSETS))
    if unknown:
        raise ValueError(f"unknown subsets: {', '.join(unknown)}")
    data_dir = Path(root) / DATA_DIR
    target = data_dir / "graphrag_bench"
    names = [
        name
        for subset in subsets
        for name in (f"Corpus/{subset}.json", f"Questions/{subset}_questions.json")
    ]
    unpinned = [name for name in names if name not in SHA256]
    if unpinned:
        raise DatasetError(f"no SHA-256 pin for {', '.join(unpinned)}; refusing to download")
    for name in names:
        folder = (target / name).parent
        # A symlink below eval/data must not send anything somewhere else, so check
        # before creating: resolve() follows links whose target does not exist yet.
        if not folder.resolve().is_relative_to(data_dir.resolve()):
            raise DatasetError(folder, f"resolves to a place outside {data_dir}")
        folder.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    client = client or httpx.Client(timeout=60)
    try:
        for name in names:
            _fetch(client, f"{BASE_URL}/{name}", target / name, SHA256[name])
    finally:
        if own_client:
            client.close()
    return target


def _open(client: httpx.Client, url: str, destination: Path) -> Iterator[httpx.Response]:
    """Stream ``url``, following redirects by hand so that none can leave HTTPS."""
    initial: tuple[str, str, int | None] | None = None
    left_origin = False
    for _ in range(_MAX_REDIRECTS + 1):
        request = client.build_request("GET", url)
        if request.url.scheme != "https":
            raise DatasetError(
                destination, "refusing to download over a connection that is not HTTPS"
            )
        here = (request.url.scheme, request.url.host, request.url.port)
        if initial is None:
            initial = here
        elif here != initial:
            left_origin = True  # latched: later hops stay untrusted even on the same new host
        if left_origin:
            # Credentials set on the client belong to the first host, not a redirect target.
            for name in ("authorization", "proxy-authorization", "cookie"):
                request.headers.pop(name, None)
        response = client.send(
            request,
            stream=True,
            follow_redirects=False,
            auth=None if left_origin else httpx.USE_CLIENT_DEFAULT,
        )
        try:
            if not response.is_redirect:
                yield response
                return
            location = response.headers.get("location")
            if not location:
                raise DatasetError(destination, "download failed: redirect without a location")
            url = str(response.url.join(location))
        finally:
            response.close()
    raise DatasetError(destination, "download failed: too many redirects")


def _fetch(client: httpx.Client, url: str, destination: Path, sha256: str | None = None) -> None:
    handle, temporary_name = tempfile.mkstemp(dir=destination.parent, suffix=".part")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as file:
            digest = hashlib.sha256()
            for response in _open(client, url, destination):
                if response.status_code != 200:
                    raise DatasetError(
                        destination,
                        f"download failed: HTTP status {response.status_code}; {_NETWORK_HINT}",
                    )
                size = 0
                for block in response.iter_bytes():
                    size += len(block)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise DatasetError(destination, f"larger than {MAX_DOWNLOAD_BYTES} bytes")
                    digest.update(block)
                    file.write(block)
        if sha256 is not None and digest.hexdigest() != sha256.lower():
            raise DatasetError(destination, "does not match its pinned SHA-256; it was discarded")
        temporary.replace(destination)
    except (httpx.HTTPError, httpx.InvalidURL, OSError) as error:
        detail = clean(f"{type(error).__name__}: {error}", 200)
        raise DatasetError(destination, f"download failed: {detail}; {_NETWORK_HINT}") from error
    finally:
        temporary.unlink(missing_ok=True)
