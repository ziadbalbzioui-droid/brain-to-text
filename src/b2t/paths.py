"""Find the data, whether we run on the Mac or on Kaggle."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """The folder that holds one sub-folder per session."""
    for root in (REPO / "data", Path("/kaggle/input")):
        if root.exists():
            for file in root.rglob("t15.*/data_train.hdf5"):
                return file.parent.parent
    raise FileNotFoundError("No session found. On the Mac, run: uv run python scripts/get_data.py")


def session_files(split: str) -> list[Path]:
    """Files of one split ('train', 'val' or 'test'), in chronological order.

    Some sessions have only a train file.
    """
    return sorted(data_dir().glob(f"t15.*/data_{split}.hdf5"))
