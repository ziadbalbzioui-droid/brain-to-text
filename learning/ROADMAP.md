# Roadmap

A milestone is finished when its check passes and I can explain it from a blank page.

**Before M2:** finish `ml-journey` 06-deep-learning/04 up to Part 5 (GRU, padding, masked loss,
causality test) and the `fit` loop of 03. M2 is the same code on bigger data.

## M0. Look at the data
- One notebook, one session. Plot a trial as an image (time × 512 features).
- Count trials per split and per day. How long are the trials? How many phonemes?
- Compare feature means between two far-apart days: this is the drift that goal 2 is about.
- **Check:** half a page on what is in a trial and what surprised me.

## M1. Metrics and data (`metrics.py`, `data.py`)
- **Check:** `uv run pytest tests/test_metrics.py tests/test_data.py`

## M2. CTC on one batch (`decode.py`, `model.py`, `train.py`)
- Read [Distill: Sequence Modeling with CTC](https://distill.pub/2017/ctc/).
- By hand: every path for the target "AB" over 3 frames. Then the forward recursion in NumPy,
  compared with `torch.nn.functional.ctc_loss`.
- Tiny GRU, no day layer.
- **Check:** decode and model tests pass, PER close to 0 on 8 training sentences, on the Mac.

## M3. Reproduce the acoustic baseline, on Kaggle
- First a small model for a few thousand steps. Then day layers, noise, smoothing, schedule,
  one at a time.
- **Check:** val PER in the table. Published value: 10.1%.

## M4. First submission
- Phonemes → words with a pronunciation dictionary (CMUdict) and a simple word model.
- `id,text` CSV, 1,450 rows, chronological: session, block, trial.
- **Check:** a score from Kaggle, target ≤ 25% WER.

## M5. Language model that fits in memory: score goal
- Word n-gram with pruning (KenLM) inside a CTC beam search, then rescoring by a small LLM.
- Read, after trying: [LightBeam](https://arxiv.org/abs/2603.14002) (~10 GB of RAM instead
  of ~320) and the 7th-place write-up on Kaggle.
- Tune on val only, and look at each corpus separately: random-word sentences punish a strong LM.
- **Check:** test WER ≤ 10%. Stretch: below the organisers' 6.7%.

## M6. The question: recalibrating on a new day
- Train without the last days. For each of them, adapt with k = 0, 5, 10, 20, 50 sentences.
- Compare: no adaptation, day layer only, whole network.
- Same evaluation sentences for every k, several random draws of the k sentences, bootstrap CI.
- Read how the NEJM paper calibrates new days first, and state what is different here.
- **Check:** one figure (PER against k) and one page of text.
