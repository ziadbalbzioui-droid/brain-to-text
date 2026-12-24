"""Download a few sessions to data/ for local work. The full data (~11 GB) stays on Kaggle.

    uv run python scripts/get_data.py                    # one session
    uv run python scripts/get_data.py t15.2025.04.13     # another one
"""

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

COMPETITION = "brain-to-text-25"
TIMEOUT = 600  # seconds per file
REMOTE = "t15_copyTask_neuralData/hdf5_data_final"
DATA = Path(__file__).resolve().parents[1] / "data" / "hdf5_data_final"


def fetch(session: str, split: str) -> str:
    name = f"data_{split}.hdf5"
    target = DATA / session / name
    if target.exists():
        return f"ok      {session} {split} (already here)"
    # Depending on its version, the Kaggle CLI zips the file or recreates the remote folders.
    # So download to a temporary folder, find the file, and move it into place once complete.
    with tempfile.TemporaryDirectory(dir=DATA, prefix=".download-") as tmp:
        try:
            r = subprocess.run(
                ["kaggle", "competitions", "download", COMPETITION,
                 "-f", f"{REMOTE}/{session}/{name}", "-p", tmp],
                capture_output=True, text=True, timeout=TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return f"missing {session} {split} | not finished after {TIMEOUT} s, try again"
        for archive in list(Path(tmp).rglob("*.zip")):
            with zipfile.ZipFile(archive) as z:
                z.extract(name, tmp)
        found = list(Path(tmp).rglob(name))
        if r.returncode or not found:
            return f"missing {session} {split} | {(r.stdout + r.stderr).strip()[-300:]}"
        target.parent.mkdir(exist_ok=True)
        found[0].rename(target)
    return f"ok      {session} {split}"


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for session in sys.argv[1:] or ["t15.2023.08.13"]:
        for split in ("train", "val", "test"):
            print(fetch(session, split), flush=True)


if __name__ == "__main__":
    main()
