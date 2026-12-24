"""Milestone 2 (greedy). Milestone 5 adds beam search with a language model here."""

import torch


def ctc_collapse(path: list[int]) -> list[int]:
    """Frame-level path -> label sequence. The order of the two steps matters: which, and why?"""
    raise NotImplementedError


def greedy_decode(logits: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
    """Best class per frame, then collapse. logits (B, T, C). Ignore frames past lengths[b]."""
    raise NotImplementedError
