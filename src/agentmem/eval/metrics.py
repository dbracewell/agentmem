"""Benchmark metrics (F-13).

A metric with nothing to measure returns ``None``, never a made-up 0 or 1.
"""

import math
import shutil
import string
import subprocess
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from agentmem.eval.types import BenchItem, Verdict
from agentmem.models import GraphStats

_ARTICLES = {"a", "an", "the"}
_VRAM_QUERY = ["--query-gpu=memory.used", "--format=csv,noheader,nounits"]


# --- Answer text ------------------------------------------------------------


def _tokens(text: str) -> list[str]:
    """SQuAD normalization: lower case, no punctuation, no articles."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(
        char
        for char in text
        if char not in string.punctuation and not unicodedata.category(char).startswith("P")
    )
    tokens = text.split()
    # An answer such as "A" (a grade) is not an article, so never drop every token.
    return [token for token in tokens if token not in _ARTICLES] or tokens


def token_f1(prediction: str, gold: str) -> float:
    """Harmonic mean of token precision and recall after normalization."""
    predicted, expected = _tokens(prediction), _tokens(gold)
    if not predicted or not expected:
        return float(predicted == expected)
    shared = (Counter(predicted) & Counter(expected)).total()
    return 2 * shared / (len(predicted) + len(expected))


def exact_match(prediction: str, gold: str) -> bool:
    """Whether the normalized answers are the same."""
    return _tokens(prediction) == _tokens(gold)


# --- Judged accuracy --------------------------------------------------------


@dataclass(frozen=True)
class JudgeScore:
    accuracy: float | None
    """``correct / judged``."""
    correct: int
    judged: int
    """Answers with a readable verdict."""
    unparseable: int
    """Answers without one; they are left out of ``accuracy``."""


def judge_accuracy(verdicts: Iterable[Verdict]) -> JudgeScore:
    counts = Counter(verdicts)
    correct = counts[Verdict.CORRECT]
    judged = correct + counts[Verdict.INCORRECT]
    return JudgeScore(
        accuracy=correct / judged if judged else None,
        correct=correct,
        judged=judged,
        unparseable=counts[Verdict.UNPARSEABLE],
    )


def contradiction_accuracy(results: Iterable[tuple[BenchItem, Verdict]]) -> JudgeScore:
    """Judge accuracy over the items that test a knowledge update.

    This covers questions about the current state and about the past (``as_of``).
    """
    return judge_accuracy(verdict for item, verdict in results if item.tests_update)


# --- Graph size and speed ---------------------------------------------------


def compression_ratio(before: GraphStats, after: GraphStats) -> float | None:
    """Nodes plus edges before consolidation over after it; above 1 means the graph shrank.

    Nodes are canonical entities and edges are active claims.
    """
    size_after = after.entities + after.active_claims
    if not size_after:
        return None
    return (before.entities + before.active_claims) / size_after


def throughput(count: int, seconds: float) -> float | None:
    """Items processed per second."""
    if count < 0 or not (math.isfinite(seconds) and seconds >= 0):
        raise ValueError("count and seconds must be finite and not negative")
    return count / seconds if seconds else None


def p95_latency(latencies: Sequence[float]) -> float | None:
    """95th percentile, interpolated linearly, in the unit of ``latencies``."""
    if not latencies:
        return None
    if not all(math.isfinite(value) and value >= 0 for value in latencies):
        raise ValueError("latencies must be finite and not negative")
    return float(np.percentile(latencies, 95))


# --- Hardware ---------------------------------------------------------------


def probe_vram() -> int | None:
    """MiB of GPU memory in use now, summed over GPUs, from ``nvidia-smi``.

    ``None`` when there is no such tool (including on Apple Silicon) or it gives no number.
    """
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return None
    try:
        done = subprocess.run(  # noqa: S603 - no shell; resolved nvidia-smi path, constant args
            [tool, *_VRAM_QUERY], capture_output=True, text=True, timeout=10, check=True
        )
        used = [int(line) for line in done.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return sum(used) if used else None
