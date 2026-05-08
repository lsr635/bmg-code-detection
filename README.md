# project_lsr

Clean, code-only version of the original `nlp` project for GitHub submission.

## What is included

This repository keeps source code and scripts from:

- `classification/`
- `classification/unixcoder/`
- `classification/v3/`
- `codeBert/`
- `codet5/`
- `starcoder/`

## What is excluded

To keep this repo lightweight and reproducible, generated artifacts are intentionally removed:

- model checkpoints (`*.pt`, `*.pth`, `*.bin`, `*.ckpt`)
- datasets and processed features
- inference/training outputs and result files
- logs and temporary files

Typical excluded directories include `data/`, `models/`, `results/`, `logs/`, `mlp_features/`, `scalers/`, and `output/`.

## Notes

- If you need to re-run experiments, prepare your own dataset and output folders locally.
- Use `.gitignore` to prevent artifact files from being committed.
