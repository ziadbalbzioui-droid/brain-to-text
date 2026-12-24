"""Milestones 2 and 3. Training entry point, the same command on the Mac and on Kaggle.

    uv run python -m b2t.train --config configs/debug.yaml --out runs/debug
"""

import argparse
from pathlib import Path

import yaml


def train(cfg: dict, out: Path, resume: Path | None) -> None:
    """Yours to write. What the Kaggle runner relies on:

    - write everything to `out`: that folder is all that survives a session
    - save `last.pt` regularly (model, optimizer, scheduler, scaler, step, config)
    - stop cleanly after cfg['max_hours'], before Kaggle kills the session
    - if `resume` is given, it is a `last.pt` to continue from
    - log train loss, val loss and val PER to a CSV in `out`
    - keep `best.pt`, chosen on val PER, not on val loss
    """
    raise NotImplementedError


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    train(yaml.safe_load(a.config.read_text()), a.out, a.resume)


if __name__ == "__main__":
    main()
