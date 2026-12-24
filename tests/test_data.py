import h5py
import numpy as np
import torch

from b2t.data import collate, load_trials


def write_session(path, with_labels=True):
    """Fake file with the competition's layout. Key order differs from trial order on purpose."""
    with h5py.File(path, "w") as f:
        for key, trial, t in [("trial_0010", 2, 30), ("trial_0002", 10, 50)]:
            g = f.create_group(key)
            g["input_features"] = np.full((t, 512), trial, dtype=np.float32)
            g.attrs.update(n_time_steps=t, session="t15.2023.08.13", block_num=1, trial_num=trial)
            if with_labels:
                g["seq_class_ids"] = np.array([5, 6, 7, 0, 0], dtype=np.int32)
                g.attrs.update(seq_len=3, sentence_label="hello")


def test_load_trials(tmp_path):
    write_session(tmp_path / "a.hdf5")
    trials = load_trials(tmp_path / "a.hdf5")
    assert [t["trial_num"] for t in trials] == [2, 10]
    assert trials[0]["features"].shape == (30, 512)
    assert trials[0]["labels"].tolist() == [5, 6, 7]
    assert trials[0]["sentence"] == "hello"


def test_load_trials_without_labels(tmp_path):
    write_session(tmp_path / "a.hdf5", with_labels=False)
    trial = load_trials(tmp_path / "a.hdf5")[0]
    assert trial["labels"] is None and trial["sentence"] is None


def test_collate_pads_right_and_keeps_lengths():
    trials = [
        {"features": np.ones((3, 512), np.float32), "labels": np.array([1, 2])},
        {"features": np.ones((5, 512), np.float32), "labels": np.array([3])},
    ]
    b = collate(trials)
    assert b["features"].shape == (2, 5, 512) and b["labels"].shape == (2, 2)
    assert b["feature_lengths"].tolist() == [3, 5] and b["label_lengths"].tolist() == [2, 1]
    assert torch.all(b["features"][0, 3:] == 0) and torch.all(b["features"][0, :3] == 1)
