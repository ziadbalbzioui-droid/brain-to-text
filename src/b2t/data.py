"""Milestone 1. From HDF5 files to padded batches."""

from pathlib import Path

import torch


def load_trials(path: Path) -> list[dict]:
    """Read one session file. One dict per trial, in (block_num, trial_num) order:

    features   float32 array (T, 512), 20 ms per time step
    labels     int64 array (L,), phoneme ids, padding removed (None for test)
    sentence   str (None for test)
    session, block_num, trial_num

    In the file, each trial is an h5py group. Datasets: 'input_features', 'seq_class_ids'.
    Attributes: 'n_time_steps', 'seq_len', 'sentence_label', 'session', 'block_num', 'trial_num'.
    Open one with h5py and look before you write this. Mind the order: h5py lists keys as strings.
    """
    raise NotImplementedError


def collate(trials: list[dict]) -> dict[str, torch.Tensor]:
    """Pad a list of trials into a batch. Zeros on the right.

    features (B, T_max, 512)   feature_lengths (B,)
    labels   (B, L_max)        label_lengths   (B,)
    """
    raise NotImplementedError
