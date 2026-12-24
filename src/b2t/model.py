"""Milestones 2 and 3. The acoustic model: neural features -> phoneme logits."""

import torch
from torch import nn


def output_lengths(lengths: torch.Tensor, patch_size: int, stride: int) -> torch.Tensor:
    """Number of frames left after cutting `lengths` time steps into full patches.

    CTC needs these lengths, not the original ones.
    """
    raise NotImplementedError


class GRUDecoder(nn.Module):
    """Features (B, T, 512) -> logits (B, T', 41).

    Published baseline, to reproduce in this order:
      1. patches of 14 time steps, stride 4, flattened     (B, T', 14 * 512)
      2. GRU, 5 layers of 768 units, dropout 0.4
      3. linear layer to 41 classes
      4. (M3) before the patches, one 512 -> 512 linear layer per recording day, then softsign
    Start tiny (1 layer, 64 units) until one batch overfits.
    """

    def __init__(self, n_days: int, n_units: int, n_layers: int, dropout: float,
                 patch_size: int, stride: int):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor, day: torch.Tensor) -> torch.Tensor:
        """day (B,): index of the recording session of each trial."""
        raise NotImplementedError
