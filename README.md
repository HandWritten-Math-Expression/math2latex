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

<img src="frontend/assets/logo.png" alt="Math2LaTeX Logo" width="72" />

> Handwritten Math Expressions → Canonical LaTeX, Step-by-Step CAS Solutions & Interactive Graphs

Math2LaTeX is a full-stack handwritten math recognition and symbolic math workbench. Sketch expressions on an interactive HTML5 canvas, convert strokes to canonical LaTeX with a PyTorch CNN + Row Bi-LSTM + Transformer model grounded in [Deng et al., "Image-to-Markup Generation with Coarse-to-Fine Attention" (ICML 2017)](https://arxiv.org/abs/1609.04938), inspect rule-by-rule SymPy derivations, and plot functions interactively on Desmos—with zero login required.

## Highlights

- **Handwriting Recognition:** Captures raw `(x, y)` strokes, normalizes height to `128 px` (`pad=8`), and decodes LaTeX via beam search (`CNNEncoder` → `RowEncoder` → Transformer Decoder).
- **Live Editable LaTeX & Presets:** KaTeX real-time math rendering, editable LaTeX box, replayable recorded handwriting presets, PNG export, and browser-local session history.
- **Step-by-Step SymPy CAS:** Supports equation solving (single & multi-variable), simplification, factoring, expansion, differentiation (`d/dx`, including expressions starting with `\frac{d}{dx}`), indefinite & definite integration, limits, continuity, and differentiability.
- **Interactive Graphing & Insights:** Plots explicit functions, implicit curves (e.g. `x² + y² = 25`), parameter sliders, geometric insights (roots, y-intercept, extrema, symmetry), and definite integral area shading alongside the antiderivative curve.
- **Zero-Auth Landing & Workspace:** Landing page at `/` and interactive workspace at `/app`.

## Architecture

```
Canvas strokes → height-normalized raster (128px) → 6-layer CNN encoder
    → Row Bi-LSTM + 2D PE → Transformer decoder (beam search) → Canonical LaTeX
    → SymPy CAS + step generator & function insights + Desmos plotter
```

<img width="850" height="1100" alt="Math2LaTeX Architecture" src="https://github.com/user-attachments/assets/3ef26e1e-8c2b-44f0-b8da-bc88af65326e" />

## Quick Start (Web App)

### Run Locally

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install backend + model dependencies
pip install -r backend/requirements.txt

# 3. Start the FastAPI server (serves landing page at / and workspace at /app)
uvicorn backend.app:app --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860` for the landing page or `http://localhost:7860/app` for the workspace.

### Run with Docker

```bash
docker build -t math2latex:latest .
docker run -d --name math2latex -p 7860:7860 math2latex:latest
```

> **Note:** If you run without `checkpoints/best.pt`, or set `MOCK_MODEL=1`, the backend automatically falls back to deterministic mock predictions so the UI and CAS solver can still be tested.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `7860` | Server HTTP port (`8000` when running `backend/app.py` directly) |
| `CHECKPOINT_PATH` | `checkpoints/best.pt` | Path to trained PyTorch model checkpoint |
| `MOCK_MODEL` | `0` | Set to `1` to force mock stroke prediction mode |
| `TORCH_NUM_THREADS` | `2` (`1` in Docker) | PyTorch CPU intra-op thread count |
| `CONCURRENT_WORKERS` | `2` (`1` in Docker) | Semaphore limit for concurrent model inference |
| `SOLVER_TIMEOUT_SECONDS` | `3.5` | SymPy CAS execution timeout per request |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins for production |

*(Note: [frontend/index.html](frontend/index.html) uses Desmos's public evaluation API key for plotting; if you deploy at scale, replace it with your own Desmos API key.)*

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Product landing page ([frontend/landing.html](frontend/landing.html)) |
| `GET` | `/app` | Interactive workspace ([frontend/index.html](frontend/index.html)) |
| `GET` | `/api/health` | Health status, model/mock mode, device |
| `GET` | `/api/v1/examples` | Recorded handwriting presets |
| `POST` | `/api/v1/predict/strokes` | Convert canvas stroke arrays into LaTeX |
| `POST` | `/api/v1/solve` | Solve/simplify/calculus CAS result + step trace |
| `POST` | `/api/v1/analyze` | Extract free variables and graphability |
| `POST` | `/api/v1/insights` | Compute roots, y-intercept, extrema, and symmetry |

Interactive Swagger documentation is available at `/docs`.

## Testing

```bash
# Backend schema, CAS solver, and inference service tests
pytest backend/tests/test_api.py -v

# Model, data pipeline, and metric tests (requires full training deps)
pip install -r requirements.txt
pytest tests/ -v
```

## Training Pipeline (CROHME)

```bash
# 1. Install full training dependencies
pip install -r requirements.txt

# 2. Download CROHME InkML dataset
python scripts/download_crohme.py

# 3. Cache parsed strokes & vocab to data/cached/
python scripts/cache_dataset.py --data_dir data/raw/crohme --output_dir data/cached

# 4. Visual smoke test (synthetic strokes)
python scripts/test_data.py

# 5. Train model (see notebooks/train_colab.ipynb for Colab GPU setup)
python scripts/train.py --config configs/train_config.yaml

# 6. Evaluate checkpoint
python scripts/evaluate.py --config configs/train_config.yaml --checkpoint checkpoints/best.pt
```

## Project Structure

```
Math2Latex/
├── Dockerfile                    # Production CPU container (port 7860)
├── LICENSE                       # MIT License
├── requirements.txt              # Full training + model dependencies
├── configs/train_config.yaml     # Model & training hyperparameters
├── backend/
│   ├── app.py                    # FastAPI app, routes, CAS & ML endpoints
│   ├── service.py                # Checkpoint loading, stroke rasterization & inference
│   ├── solver.py                 # Timeout-guarded SymPy CAS engine
│   ├── steps.py                  # Rule-by-step derivation builders
│   ├── insights.py               # Roots, intercepts, extrema & symmetry analysis
│   ├── schemas.py                # Pydantic request/response schemas
│   ├── examples.py               # Built-in handwritten stroke presets
│   ├── requirements.txt          # Slim runtime dependencies
│   └── tests/test_api.py         # Backend API & CAS unit tests
├── frontend/
│   ├── assets/logo.png           # Brand logo & favicon
│   ├── landing.html              # Product landing page (/)
│   └── index.html                # Interactive canvas, CAS & Desmos workspace (/app)
├── model/
│   ├── encoder.py                # Deng et al. 6-layer CNN + Row Bi-LSTM encoder
│   ├── positional.py             # 2D sinusoidal positional encoding
│   ├── decoder.py                # Custom Transformer decoder
│   ├── coverage.py               # CoMER-style coverage attention module
│   ├── math2latex.py             # Full encoder-decoder model
│   └── inference.py              # Greedy & length-penalized beam search
├── data/
│   ├── inkml_parser.py           # CROHME InkML parser
│   ├── stroke_renderer.py        # Canonical height-normalized stroke rasterizer
│   ├── augmentation.py           # Stroke-level jitter/rotation/scale augmentation
│   ├── normalize_latex.py        # LaTeX token canonicalization
│   ├── vocab.py                  # 123-token vocabulary builder
│   └── dataset.py                # Width-bucketed PyTorch Dataset & DataLoader
├── scripts/                      # Dataset download, caching, training & evaluation
├── notebooks/train_colab.ipynb   # Google Colab training notebook
├── checkpoints/                  # Saved checkpoints (best.pt tracked via Git LFS)
├── tests/                        # Model & data pipeline unit tests
└── utils/                        # ExpRate/BLEU metrics & SymPy validation helpers
```

## Data Pipeline & Splits

1. **InkML files** → parsed strokes + canonicalized LaTeX tokens
2. **Cached as `.pkl`** per split for fast Colab/GPU loading
3. **Rendered on-the-fly** from strokes (`height=128`, `line_frac=0.02`, `pad=8`) with stroke-level augmentation
4. **Width-bucketed batching** minimizes padding waste

| Split | Source | Count | Purpose |
|-------|--------|-------|---------|
| Train | CROHME 2013+2014 train | ~8,400 | Training |
| Val | 5% held out from train | ~440 | Checkpoint selection |
| Test | CROHME 2014 test | 986 | Evaluation |
| Test | CROHME 2016 test | 1,147 | Evaluation |
| Test | CROHME 2019 test | TBD | Evaluation |

## Reference Baselines

| Model | CROHME '14 | CROHME '16 | CROHME '19 |
|-------|-----------|-----------|-----------|
| Deng et al. (architecture base) | 38.74 | — | — |
| WAP | 46.55 | 44.55 | — |
| BTTR | 53.96 | 52.31 | 52.96 |
| CoMER | 59.33 | 59.81 | 62.97 |

## Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request for bug fixes, additional SymPy CAS rule explanations, or UI enhancements.

## License

Code in this repository is licensed under the [MIT License](LICENSE).  
The CROHME dataset used for training remains subject to its own academic dataset license terms.
