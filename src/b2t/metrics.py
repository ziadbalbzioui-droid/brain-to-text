"""Milestone 1. Error rates: the same code gives PER (phonemes) and WER (words)."""

from collections.abc import Sequence


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Minimum number of substitutions, insertions and deletions turning `hyp` into `ref`.

    Works on any sequences: list of words, list of phoneme ids, string.
    Hint: dynamic programming, D[i, j] = distance between ref[:i] and hyp[:j].
    """
    raise NotImplementedError


def error_rate(refs: Sequence[Sequence], hyps: Sequence[Sequence]) -> float:
    """Aggregate error rate: total edits / total reference length.

    This is NOT the mean of the per-sentence rates. The competition uses the aggregate.
    """
    raise NotImplementedError
