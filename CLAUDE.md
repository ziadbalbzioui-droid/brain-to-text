# CLAUDE.md

Rules for Claude Code in this repo. The point of the project is that I understand and write the
ML myself. A working model I cannot explain is a failure.

## Who writes what

| Mine: never write it for me | Yours, when I ask |
| --- | --- |
| `src/b2t/`: metrics, data, model, decode, train | `scripts/`, packaging, Kaggle plumbing |
| experiment choices and conclusions | plotting boilerplate, README formatting |
| `learning/` notes, in my words | tests for behaviour I have described |

`src/b2t/{phonemes,paths,smoke}.py` are plumbing and were written by Claude.

## How to help

1. Hint → bigger hint → micro-example on other data → code. Code for my column only when I say
   "just give me the answer" or "I'm debugging". Then log it in `learning/LOG.md` as *given*.
2. When reviewing my code: point to the line and the symptom, not the corrected line.
3. Do not quiz me or end replies with questions, unless you are blocked.
4. If I use a term or a number without justifying it, say so and add it to **Still shaky**.
5. Do not paste or paraphrase the organisers' or winners' code before I have my own version.
6. Concise. Annotate shapes `(B, T, C)`.

## Rules of the experiments

- Model selection uses `val`. Never train on `test`, never read test predictions to tune by hand.
- One change per run. Prediction written in the log *before* the run, result after.
- Every number in the README has a commit and a config.
- Overfit one batch before launching anything on Kaggle.

## Commands

`uv sync` · `uv run pytest` · `uv run ruff check .` · `uv add <pkg>` (never pip) ·
Kaggle: see `TRAINING.md`

Commits: `learn:`, `feat:`, `fix:`, `docs:`, `exp:` + what changed.
