---
title: Math2LaTeX
emoji: ∑
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Math2LaTeX

> Handwritten Math Expression → LaTeX using CNN + Transformer Decoder

Converts handwritten mathematical expressions (from a drawing canvas) into LaTeX markup. Grounded in [Deng et al., "Image-to-Markup Generation with Coarse-to-Fine Attention", ICML 2017](https://arxiv.org/abs/1609.04938).

## Architecture

```
Canvas strokes → render (height-normalized) → CNN encoder (paper Table 1)
    → Row Bi-LSTM + 2D PE → Transformer decoder (2-3 layers) → LaTeX tokens
```

<img width="850" height="1100" alt="image" src="https://github.com/user-attachments/assets/3ef26e1e-8c2b-44f0-b8da-bc88af65326e" />


## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Get the CROHME dataset

```bash
python scripts/download_crohme.py
# Follow the instructions to download and place InkML files
```

### 3. Cache the data

```bash
python scripts/cache_dataset.py --data_dir data/raw/crohme --output_dir data/cached
```

### 4. Run smoke tests

```bash
# Visual smoke test (works without real data — uses synthetic strokes)
python scripts/test_data.py

# Unit tests
pytest tests/ -v
```

### 5. Train (on Colab)

```bash
python scripts/train.py --config configs/train_config.yaml
```

## Project Structure

```
Math2Latex/
├── configs/train_config.yaml      # all hyperparameters
├── data/
│   ├── inkml_parser.py            # InkML → strokes + labels
│   ├── stroke_renderer.py         # strokes → grayscale image
│   ├── augmentation.py            # stroke-level augmentation
│   ├── normalize_latex.py         # LaTeX canonicalization
│   ├── vocab.py                   # token vocabulary
│   └── dataset.py                 # Dataset + bucketed DataLoader
├── model/
│   ├── encoder.py                 # CNN + Row Encoder
│   ├── positional.py              # 2D sinusoidal PE
│   ├── decoder.py                 # Custom Transformer decoder
│   ├── coverage.py                # CoMER-style attention refinement
│   ├── math2latex.py              # full model
│   └── inference.py               # greedy/beam search
├── utils/
│   ├── metrics.py                 # ExpRate, BLEU
│   └── validation.py              # sympy validation
├── scripts/
│   ├── download_crohme.py         # dataset download
│   ├── cache_dataset.py           # parse → .pkl cache
│   ├── test_data.py               # visual smoke test
│   ├── train.py                   # training script
│   └── evaluate.py                # evaluation script
├── tests/                         # pytest tests
├── notebooks/train_colab.ipynb    # Colab training notebook
├── checkpoints/                   # saved models
└── reports/accuracy_report.md     # evaluation report
```

## Data Pipeline

1. **InkML files** → parsed strokes + LaTeX labels
2. **Cached as .pkl** per split (fast loading on Colab)
3. **Rendered on-the-fly** from strokes (enables augmentation)
4. **Width-bucketed batching** minimizes padding waste

## Splits

| Split | Source | Count | Purpose |
|-------|--------|-------|---------|
| Train | CROHME 2013+2014 train | ~8,400 | Training |
| Val | 5% held out from train | ~440 | Checkpoint selection |
| Test | CROHME 2014 test | 986 | Evaluation |
| Test | CROHME 2016 test | 1,147 | Evaluation |
| Test | CROHME 2019 test | TBD | Evaluation |

## Baselines

| Model | CROHME '14 | CROHME '16 | CROHME '19 |
|-------|-----------|-----------|-----------|
| Deng et al. (this paper) | 38.74 | — | — |
| WAP | 46.55 | 44.55 | — |
| BTTR | 53.96 | 52.31 | 52.96 |
| CoMER | 59.33 | 59.81 | 62.97 |

## License

Academic use. CROHME dataset subject to its own license terms.
