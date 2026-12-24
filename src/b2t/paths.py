"""Find the data, whether we run on the Mac or on Kaggle."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SESSION = re.compile(r"t15\.\d{4}\.\d{2}\.\d{2}")


def data_dir() -> Path:
    """The folder that holds one sub-folder per session."""
    for root in (REPO / "data", Path("/kaggle/input")):
        if root.exists():
            for path in sorted(root.rglob("t15.*")):
                if path.is_dir() and SESSION.fullmatch(path.name):
                    return path.parent
    raise FileNotFoundError("No session found. On the Mac, run: uv run python scripts/get_data.py")


def session_files(split: str) -> list[Path]:
    """Files of one split ('train', 'val' or 'test'), in chronological order.

    Some sessions have only a train file.
    """
    return sorted(data_dir().glob(f"t15.*/data_{split}.hdf5"))
