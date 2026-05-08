# Binary Machine-Generated Code Detection

CSIT5520 Natural Language Processing group project repository.

Task focus: binary classification of source code as human-written (0) vs machine-generated (1), aligned with SemEval-2026 Task 13.

Task link:
https://github.com/mbzuai-nlp/SemEval-2026-Task13

## Repository Scope

This is a code-only release. Large artifacts are intentionally excluded:

- datasets and intermediate feature files
- model checkpoints
- training and inference outputs
- logs and cache files

The exclusion rules are managed in .gitignore.

## Method Overview

The project contains multiple modeling paths:

1. Feature-based pipeline
- Generate code descriptions (CodeT5 or Qwen).
- Compute entropy statistics from StarCoder token distributions.
- Compute CodeBERT embeddings.
- Train a two-branch MLP classifier.

2. Sequence-model fine-tuning pipeline
- Fine-tune UniXcoder-style sequence classifier for binary detection.

3. Ensemble pipeline
- Stack predictions from multiple base models with logistic regression and calibration.

## Project Structure

- classification/
	- train.py, inference.py: early 5-fold two-branch MLP pipeline.
	- train_v2.py, inference_v2.py: improved MLP pipeline (feature-mode ablation, invariant entropy features).
	- finetune_codebert_v3.py: advanced sequence-model fine-tuning pipeline.
	- analyze_distribution.py: train/test feature distribution analysis.
	- unixcoder/: UniXcoder train/inference scripts.
	- v3/: transpilation augmentation, alternate fine-tuning, and stacking ensemble scripts.
- codeBert/
	- compute_codebert_embedding.py: extract CodeBERT embeddings from code snippets.
- codet5/
	- generate_descriptions.py: generate descriptions with CodeT5.
	- generate_qwen.py: generate descriptions with Qwen.
- starcoder/
	- compute_entropy.py: compute entropy-based statistical features.

## Environment Setup

Suggested Python packages:

- torch
- transformers
- scikit-learn
- pandas
- numpy
- scipy
- pyarrow
- tqdm

Example installation:

```bash
pip install torch transformers scikit-learn pandas numpy scipy pyarrow tqdm
```

## Important Path Notes

Many scripts contain hard-coded paths from the original training environment (for example /home/sliufo/...).

Before running, update each script CONFIG section (or top-level constants) to your local paths.

This applies especially to:

- dataset parquet paths
- output directories
- model/checkpoint directories

## Expected Data Formats

1. For classification/train_v2.py and classification/inference_v2.py

Expected parquet columns include:

- label
- entropy features:
	- entropy_mean, entropy_std, entropy_max, entropy_min
	- entropy_median, entropy_skewness, entropy_kurtosis
	- entropy_q25, entropy_q75, entropy_iqr
- embedding features:
	- codebert_0 ... codebert_767

Typical filenames used by defaults:

- data/data_with_all_features.parquet
- data/val_data_with_all_features.parquet
- data/test_data_with_all_features.parquet

2. For sequence fine-tuning scripts

Required columns typically include:

- code
- label

Optional but often used:

- language
- generator

## Suggested Run Order

### A. Feature-based pipeline

1. Generate descriptions (optional, model-dependent)

```bash
python codet5/generate_qwen.py
```

2. Compute entropy features

```bash
python starcoder/compute_entropy.py
```

3. Compute CodeBERT embeddings

```bash
python codeBert/compute_codebert_embedding.py
```

4. Prepare merged parquet feature files for train/val/test

5. Train and evaluate MLP v2

```bash
python classification/train_v2.py
python classification/inference_v2.py
```

### B. Sequence-model pipeline

Option 1:

```bash
python classification/finetune_codebert_v3.py
```

Option 2:

```bash
python classification/unixcoder/train.py
python classification/unixcoder/inference.py
```

### C. Ensemble pipeline

After required base-model prediction files are generated:

```bash
python classification/v3/ensemble.py
```

## About Shell Scripts

The .sh files are SLURM-oriented launch scripts from the original cluster environment.
You will likely need to change:

- conda environment names
- working directory paths
- SLURM account/partition settings

## Outputs

Typical output locations used by scripts:

- models/
- scalers/
- results/
- output/

These folders are ignored by git in this repository.
