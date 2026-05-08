# Self-Supervised Learning for Motor-Imagery EEG

This repository contains the self-supervised learning (SSL) experiments for binary motor-imagery classification on the OpenBMI MI data. The code evaluates whether unlabeled EEG pretraining improves low-label downstream transfer under inter-session and inter-subject shifts.

The final release includes source code, fixed split files, selected model checkpoints, metrics tables, and paper-ready plots. The full OpenBMI data are referenced but not committed.

## Results

The table reports the final downstream test performance at 100% labeled training data. “Accuracy” is balanced accuracy. Hyperparameters were selected using validation metrics only; test metrics were evaluated after selection.

| Protocol | Encoder | SSL objective | Embed dim | SSL LR | Temp. | Mask | SSL epoch | Val acc. | Test acc. | Kappa | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inter-session | CNN | Contrastive | 64 | 0.0010 | 0.20 | - | 14 | 0.602 | 0.593 | 0.186 | 0.593 |
| Inter-session | CNN | Masked | 128 | 0.0003 | - | 0.25 | 20 | 0.604 | 0.597 | 0.195 | 0.597 |
| Inter-session | Transformer | Contrastive | 128 | 0.0003 | 0.10 | - | 20 | 0.608 | 0.595 | 0.191 | 0.595 |
| Inter-session | Transformer | Masked | 64 | 0.0003 | - | 0.40 | 19 | 0.599 | 0.598 | 0.195 | 0.596 |
| Inter-subject | CNN | Contrastive | 128 | 0.0010 | 0.20 | - | 19 | 0.578 | 0.569 | 0.139 | 0.569 |
| Inter-subject | CNN | Masked | 128 | 0.0003 | - | 0.40 | 15 | 0.579 | 0.562 | 0.125 | 0.560 |
| Inter-subject | Transformer | Contrastive | 128 | 0.0010 | 0.20 | - | 20 | 0.585 | 0.568 | 0.136 | 0.567 |
| Inter-subject | Transformer | Masked | 64 | 0.0010 | - | 0.25 | 19 | 0.576 | 0.570 | 0.140 | 0.568 |

Full machine-readable tables are in:

- `results/tables/final_results.csv`
- `results/grid/summary.csv`
- `results/label_sweep/summary.csv`

## Figures

![Best accuracy by protocol/model/objective](results/figures/accuracy_bars.png)

![Low-label accuracy and kappa](results/figures/label_sweep.png)

![Confusion matrices at full label fraction](results/figures/confusion_lf1.png)

## Repository Layout

```text
src/mi_ssl/             Reusable data, model, SSL objective, training, and metric code
configs/                Grid/label-sweep configs and fixed split CSV files
data/                   Data instructions plus a tiny sample dataset
scripts/                One-command experiment and plotting entry points
tests/                  Minimal unit tests for core utilities
results/                Curated final checkpoints, tables, plots, and summary files
notebooks/              Supporting baseline, preprocessing, and presentation notebooks
```

## Data

Download the MI portion of the OpenBMI supporting dataset from GigaDB dataset 100542:

<https://gigadb.org/dataset/100542>

The full dataset should be placed locally at:

```text
data/openbmi_preprocessed_base/
```

Expected preprocessed layout:

```text
data/openbmi_preprocessed_base/meta.csv
data/openbmi_preprocessed_base/sess01_subj01_EEG_MI.npz
data/openbmi_preprocessed_base/sess02_subj01_EEG_MI.npz
...
```

A tiny sample is included at `data/sample_openbmi/` for structure inspection and lightweight utility testing. The full dataset is ignored by `.gitignore`.

## Setup

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

The experiments use fixed random seed `42` by default. Device selection is automatic: CUDA, then macOS MPS, then CPU. To force Apple Silicon acceleration, pass `--device mps`.

## Reproduce

The release already contains final outputs, so rerunning is optional. To regenerate everything from the downloaded/preprocessed OpenBMI data:

```bash
make reproduce
```

Individual commands:

```bash
make splits       # writes configs/splits/
make grid         # validation-only SSL grid; skips test
make label-sweep  # low-label downstream evaluation using selected SSL checkpoints
make plots        # regenerates results/figures/
```

Direct script equivalents:

```bash
python scripts/grid_search.py --skip_test
python scripts/label_sweep.py --best_json results/grid/best_by_val.json
python scripts/plot_results.py
```

To inspect the grid without training:

```bash
python scripts/grid_search.py --dry_run
```

## Method Summary

Two SSL objectives are compared:

- Contrastive pretraining with NT-Xent loss over augmented EEG trial views.
- Masked reconstruction pretraining over randomly masked EEG samples.

Two encoder families are compared:

- A compact 1D CNN encoder.
- A patch-based Transformer encoder.

Two transfer protocols are evaluated:

- Inter-session: train/validation on session 1 and test on session 2 across all subjects.
- Inter-subject: subject-disjoint train/validation/test partitions over both sessions.

SSL encoder checkpoints are selected using validation SSL loss only. Downstream linear probes are selected using validation balanced accuracy. Test results are computed after model selection.

## Artifacts

Selected final artifacts are stored under:

```text
results/checkpoints/<protocol>__<encoder>__<objective>/
```

Each selected combination contains:

- `ssl_encoder.pt`
- `downstream_linear_probe.pt`
- `config.json`
- `pretrain_config.json`
- `metrics.json`
- `test_predictions.json`
- `run.log`

## Quality Checks

Run the unit tests:

```bash
make test
```

Run linting/formatting:

```bash
make lint
make format
```
