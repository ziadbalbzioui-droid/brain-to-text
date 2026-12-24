# Brain to text

Decoding what a man with ALS is trying to say, from 256 electrodes in his speech motor cortex.
Data and benchmark: [Brain-to-Text '25](https://www.kaggle.com/competitions/brain-to-text-25)
(10,948 sentences, 45 recording days over 20 months).

**Status:** work in progress. The setup is done; the metrics, data loading and model are being
written, and no model is trained yet. Next steps: [learning/ROADMAP.md](learning/ROADMAP.md).

## Goals

1. **Score.** One model, written by me, trained on free GPUs, decoded with 16 GB of RAM or less:
   **test word error rate ≤ 10%**. That would have ranked 56th of 466 teams.
2. **Question.** Neural signals drift from day to day, so decoders have to be recalibrated.
   **How many sentences from a new day does the decoder need to get back to its usual error rate?**
   Every sentence saved is effort saved for the patient.

| Reference point | Test WER | Rank it gives |
| --- | --- | --- |
| Winner | ~1.5% | 1 |
| Organisers' baseline (their 5-gram language model needs ~300 GB of RAM) | 6.7% | 42 |
| **My goal** | **10%** | **56** |
| First real submission | 25% | 112 |

The competition closed on 31 December 2025, so these ranks are for comparison only
(computed on the public leaderboard file).

## Data

One trial = the participant tries to say one sentence shown on a screen.

| | Shape | Content |
| --- | --- | --- |
| Input | `(T, 512)` | 256 electrodes × 2 features (spike counts, spike-band power), one row per 20 ms |
| Target | `(L,)` | phoneme ids, 41 classes with the CTC blank and the silence |
| Also given | text | the sentence itself |

`T` is about 700 and `L` about 25, and nothing says which phoneme happens when: hence CTC.
There is one folder per recording day (45 in total, 41 of them with validation and test files).
Test files contain the neural activity only.

## Results

| Run | Commit | Val PER | Test WER | Notes |
| --- | --- | --- | --- | --- |
| | | | | |

## Use

```bash
uv sync
uv run pytest                          # "skipped" = not written yet
uv run python scripts/get_data.py      # one recording day (~420 MB), needs a Kaggle account
uv run python -m b2t.smoke             # checks the machine and the data
```

Training runs on Kaggle's free GPUs: see [TRAINING.md](TRAINING.md).

| Folder | Content |
| --- | --- |
| `src/b2t/` | metrics, data loading, model, decoding, training |
| `tests/` | expected behaviour, written before the code |
| `configs/` | one file per kind of run |
| `scripts/` | data download, Kaggle runner |
| `learning/` | roadmap and dated log |

## Who writes what

This is a learning project: I write the machine learning code (metrics, data, model, decoding,
training) and draw the conclusions. Claude Code wrote the tooling around it: scripts, tests and
project skeleton. The rules are in [CLAUDE.md](CLAUDE.md).

## Reference

Card et al., *An Accurate and Rapidly Calibrating Speech Neuroprosthesis*, NEJM 2024.
[Paper](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132) ·
[Data, CC0](https://doi.org/10.5061/dryad.dncjsxm85) ·
[Organisers' code](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)
