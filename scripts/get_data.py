"""Download a few sessions to data/ for local work. The full data (~11 GB) stays on Kaggle.

    uv run python scripts/get_data.py                    # one session
    uv run python scripts/get_data.py t15.2023.08.18     # another one
"""

import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "brain-to-text-25"
REMOTE = "t15_copyTask_neuralData/hdf5_data_final"
DATA = Path(__file__).resolve().parents[1] / "data" / "hdf5_data_final"

for session in sys.argv[1:] or ["t15.2023.08.13"]:
    folder = DATA / session
    folder.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        name = f"data_{split}.hdf5"
        if (folder / name).exists():
            continue
        r = subprocess.run(
            ["kaggle", "competitions", "download", COMPETITION,
             "-f", f"{REMOTE}/{session}/{name}", "-p", str(folder)],
            capture_output=True, text=True,
        )
        archive = folder / f"{name}.zip"
        if archive.exists():
            with zipfile.ZipFile(archive) as z:
                z.extract(name, folder)
            archive.unlink()
        if (folder / name).exists():
            print("ok     ", session, split)
        else:
            print("missing", session, split, "|", (r.stdout + r.stderr).strip()[-300:])
