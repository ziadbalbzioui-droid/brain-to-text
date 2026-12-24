# Training on Kaggle's GPUs

The Mac is for writing code and overfitting one batch. Real runs go to Kaggle, for free:
30 GPU hours a week, on a T4 (16 GB). The 11 GB of data is already there, nothing to upload.

## Once

1. Join the competition: <https://www.kaggle.com/competitions/brain-to-text-25/rules>
2. Check that your phone is verified in the Kaggle settings (Kaggle asks for it for GPUs).
3. `uv run python scripts/get_data.py`, then `uv run python -m b2t.smoke`

## Each run

```bash
# 1. On the Mac: tests, then one batch must overfit
uv run pytest
uv run python -m b2t.train --config configs/debug.yaml --out runs/debug

# 2. Commit (the runner refuses uncommitted code), then send
git commit -am "exp: baseline GRU"
uv run python scripts/kaggle_run.py push gru-01 --config configs/baseline.yaml

# 3. Follow it, then fetch weights, CSV and logs into runs/gru-01/
uv run python scripts/kaggle_run.py status gru-01
uv run python scripts/kaggle_run.py pull gru-01

# 4. Not finished? Continue from its last.pt, in a new run
uv run python scripts/kaggle_run.py push gru-01b --config configs/baseline.yaml --resume gru-01
```

You can close the Mac once a run is sent. The run may wait in a queue before it starts.
Use a new name for each run. `--cpu` costs no GPU quota.

## What `train.py` must handle

- **Sessions end.** Kaggle stops a run after a fixed time (9 to 12 h depending on the source).
  Save `last.pt` regularly, and stop by yourself at `max_hours`.
- **Resuming means everything:** model, optimizer, scheduler, scaler and step. With only the
  weights, the learning rate restarts from its warmup.
- **Mixed precision.** The baseline uses `bfloat16`, which a T4 does not support natively. Use
  `float16` with a `GradScaler`, and compute the CTC loss in `float32`.
- **Reading data.** `/kaggle/input` can be slow. If the GPU waits, load the files into memory
  once, at the start.
- **Two GPUs.** The T4 machine has two. Ignore the second one at first.

## Budget

The published baseline is 120,000 steps, ~3.5 h on an RTX 4090.
Measured on one Kaggle T4 on 2026-12-24, with random data, batch 64, `float16`:

| GRU | Time per 10,000 steps | 120,000 steps | GPU memory |
| --- | --- | --- | --- |
| 3 × 256 | 7 to 11 min | 1.4 to 2.3 h | 2 GB |
| 3 × 512 | 12 to 19 min | 2.4 to 3.8 h | 2 GB |
| 5 × 768 (baseline) | 24 to 40 min | 4.8 to 8 h | 3 GB |

The range is for trials padded to 600 or 1,000 time steps. Data loading, augmentation and
validation come on top, so plan the full baseline over two sessions with `--resume`.

Spend the week's hours on short runs that answer one question each, and one long run at the end.
If Kaggle is not enough, rent an RTX 4090 by the hour (RunPod, Vast.ai): the same `b2t.train`
command works there.
