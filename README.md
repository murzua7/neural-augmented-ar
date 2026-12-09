# Neural-Augmented Autoregression (`neural-augmented-ar`)

Companion code, Lean 4 formal proofs, benchmark outputs, and LaTeX manuscript for:

> **Beyond Frozen-Time Stability: Formally Verified Contractive Architectures for Neural-Augmented Autoregression**
> Matias Urzua (Department of Computer Science, University of Oxford)
> Compiled manuscript: [`paper/main.pdf`](paper/main.pdf)

## Overview

Textbook stability constraints for neural time-series models check eigenvalues at one frozen time step (placing discrete roots inside the unit disk, or continuous-time eigenvalues in the left half-plane). Across 1,045 real-world macroeconomic, financial, and public time series, we show that frozen-time bounds still permit severe multi-step forecast blow-ups through two linear-algebraic mechanisms:

1. **Discrete switching instability:** Companion matrices whose frozen-time roots stay strictly below 0.96 can still amplify shocks up to 74.36x classical Bayesian vector autoregressive (BVAR) error when poles switch rapidly across regimes.
2. **Non-normal continuous-time transient growth:** Continuous Hurwitz generators `G = -(R + J) Q` with a learned metric `Q` can push the condition number of `Q` high enough that `exp(G * dt)` explodes in Euclidean norm before decaying, producing 16 to 17 blow-ups across 925 public time series.

To resolve both failure modes without discarding autoregressive interpretability, this repository implements and formally verifies two contractive neural-augmented autoregressive architectures in double-precision (`float64`) JAX:

1. **Euclidean Clock-Warped AR/VAR (`naar/clock_warped_var.py`, `naar/univariate_fast.py`):** Fixes `Q = I` so the continuous generator `G = -s(R + J)` is strictly Euclidean-dissipative for every positive learned clock increment `dt_t > 0`, and uses the same scalar clock `dt_t` to scale predictive variance under a subordinated Ornstein-Uhlenbeck likelihood without adding a separate volatility network.
2. **Factored Pole-Cascade AR (`naar/pole_cascade_ar.py`, `naar/pole_moving_ar.py`):** Factors four time-varying autoregressive poles into a block upper-triangular normal-form state-space cascade admitting a constant, time-independent weighted Lyapunov norm. This eliminates the `l1` momentum barrier of direct-form companion contraction while keeping a smooth, algebraically invariant bubble tank `E_t in [0, E_max]` for bounded temporary excursions.

All 20 stability, invariance, likelihood-identification, and step-contraction theorems are machine-checked in Lean 4 (`lean/NAAR/`) with zero warnings, zero `sorry` placeholders, and standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).

## Headline Verified Results

Every neural model is paired against its exact zero-nested static twin trained with identical loss, optimizer, regularization, and standardization.

| Benchmark | Comparison | Result | Win Rate | Two-Sided Wilcoxon `p` |
|---|---|---:|---:|---:|
| Monash active suite (925 series) | Euclidean Clock (`Q = I`) vs Free-`Q` Hurwitz blow-ups | **0 vs 17 blow-ups** (99th pct `2.17x` vs `41.05x`) | - | - |
| Monash active suite (925 series) | Euclidean Clock (`h = 1`) vs exact static twin | **-0.60%** median RMSE | 61.6% (570/925) | `7.0e-22` |
| Monash active suite (925 series) | Factored Pole-Cascade (`h = 1`) vs exact static twin | **-1.56%** median RMSE | 59.9% (554/925) | `6.4e-9` |
| Monash active suite (925 series) | Subordinated clock variance vs constant variance (OOS NLL) | **-0.0257 nats** median | 70.8% (655/925) | `2.2e-44` |
| Monash active suite (925 series) | Subordinated clock variance vs constant variance (90% Winkler) | **-2.24%** median | 67.2% (622/925) | `2.1e-15` |
| Daily markets & crypto (42 FRED series) | Factored Pole-Cascade vs Direct `l1`-JSR (`r_1 = 0.995`) | **-4.51%** median RMSE (0 blow-ups) | 69.0% (29/42) | `0.0023` |
| Daily markets & crypto (42 FRED series) | Factored Pole-Cascade vs exact static cascade twin | **-12.36%** median RMSE | 85.7% (36/42) | `1.1e-7` |
| Daily markets & crypto (42 FRED series) | Subordinated clock variance vs constant variance (OOS NLL) | **-0.0076 nats** median | 78.6% (33/42) | `5.1e-6` |
| Daily markets & crypto (42 FRED series) | Subordinated clock variance vs constant variance (90% Winkler) | **-0.0110** median | 78.6% (33/42) | `2.2e-5` |

Honest limitations: multi-step (`h = 1..8`) pooled point-forecast deltas across all 925 Monash series are modest (`-0.07%` for Euclidean Clock-Warped AR and `-0.38%` for Factored Pole-Cascade AR) and turn slightly negative on very short series (`T < 100`) or causally differenced random walks. Full regime breakdowns, per-domain confidence intervals, and quarterly macroeconomic decompositions (United States, Chile, and Brazil) appear in [`paper/main.pdf`](paper/main.pdf) and [`paper/paper_metrics.json`](paper/paper_metrics.json).

## Repository Layout

```text
neural-augmented-ar/
├── naar/                  # Double-precision JAX models, baselines, data loader, training, evaluation
├── tests/                 # 22 float64 numerical, gradient, nesting, contraction, and anti-leakage tests
├── lean/                  # Lean 4.37.0-rc1 + Mathlib formal proofs (20 theorems + axiom audit)
│   └── NAAR/
│       ├── ClockWarpedVAR.lean   # Theorems 1-6 (clock bounds, Hurwitz, OU NLL, Q=I dissipation)
│       ├── PoleMovingAR.lean     # Theorems 7-20 (Schur roots, bubble tank, l1-JSR, pole cascade)
│       └── Audit.lean            # Automated `#print axioms` verification for all 20 theorems
├── scripts/               # Public data fetch, benchmark runners, and paper figure/table builder
├── results/               # Logged JSON outputs and SHA-256 public data manifest
└── paper/                 # LaTeX manuscript, BibTeX, 5 PDF/PNG figures, 2 TeX tables, main.pdf
```

## Quickstart

### 1. Install and run the Python test suite

Requires Python 3.11+ and JAX (CPU or CUDA GPU). All experiments and tests enforce `JAX_ENABLE_X64=1`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

ruff check naar tests scripts
JAX_ENABLE_X64=1 pytest -v
```

### 2. Machine-check all 20 Lean 4 proofs

Requires [elan](https://github.com/leanprover/elan) (the toolchain is pinned in `lean/lean-toolchain` to `leanprover/lean4:v4.37.0-rc1`).

```bash
cd lean
lake exe cache get
lake build NAAR
```

`lean/NAAR/Audit.lean` prints the axioms used by all 20 theorems during `lake build NAAR`. Every theorem depends strictly on `[propext, Classical.choice, Quot.sound]` with zero `sorry` placeholders and zero warnings.

### 3. Regenerate paper figures, tables, and PDF from logged results

All benchmark JSON files required to rebuild every figure, LaTeX table, and summary metric in `paper/` are included in `results/`.

```bash
python scripts/build_paper_assets.py \
  --macro-v1-dir results/v1_raw \
  --macro-v2-dir results/v2_stabilized \
  --macro-control results/v2_stabilized/macro_uni_static_control.json \
  --diverse-v2 results/benchmark_1000/diverse_shard_0.json results/benchmark_1000/diverse_shard_1.json \
  --diverse-v3 results/v3_paper/diverse_v3_shard_0.json results/v3_paper/diverse_v3_shard_1.json \
  --daily-cap94 results/benchmark_1000/daily_financial_results.json \
  --daily-cap995 results/benchmark_1000/daily_financial_cap995_results.json \
  --daily-v3 results/v3_paper/daily_v3_results.json \
  --daily-v3-paths results/v3_paper/daily_v3_results_paths.json \
  --out-dir paper

# Compile LaTeX manuscript (using tectonic or pdflatex + bibtex)
tectonic --outdir paper paper/main.tex
```

### 4. Re-download public benchmarks and re-run training from scratch

All Monash and FRED datasets are downloaded from keyless public HTTPS endpoints and hashed with SHA-256 into `DATA_MANIFEST.tsv` before preprocessing (no API keys and no licensed microdata are required).

```bash
python scripts/fetch_benchmark_series.py --out-dir data/benchmarks

# Run v3 Pole-Cascade + Euclidean Clock + OOS probabilistic NLL/Winkler suite (GPU recommended)
JAX_ENABLE_X64=1 python scripts/run_paper_v3_benchmarks.py \
  --suite daily \
  --data-dir data/benchmarks \
  --out results/v3_paper/daily_v3_results.json \
  --steps 320 \
  --n-starts 3

JAX_ENABLE_X64=1 python scripts/run_paper_v3_benchmarks.py \
  --suite diverse \
  --data-dir data/benchmarks \
  --out results/v3_paper/diverse_v3_shard_0.json \
  --shard-idx 0 \
  --num-shards 2 \
  --steps 260 \
  --n-starts 3
```

## AI Track Disclosure

This repository and its accompanying manuscript target the alphaXiv AI Track. Model code, unit tests, Lean 4 formal proofs, benchmark runs, figures, and manuscript sections were generated and verified by Antigravity (Google DeepMind's agentic AI assistant) running **Gemini 4 Neon** at **`xhigh`** reasoning effort, overseen by the human author who directed the research goals, audited diagnostic outputs, and approved architectural upgrades. Every theorem compiles cleanly under Lean 4.37.0-rc1 with standard axioms only, and every reported number is generated programmatically from logged experiment outputs.

## License and Citation

- **Code, scripts, tests, and Lean 4 proofs:** MIT License ([`LICENSE`](LICENSE)).
- **Manuscript (`paper/main.tex`, `paper/main.pdf`), tables, and figures:** Creative Commons Attribution 4.0 International, CC BY 4.0 ([`paper/LICENSE`](paper/LICENSE)).

Citation metadata is provided in [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{urzua2026beyond,
  author       = {Urzua, Matias},
  title        = {Beyond Frozen-Time Stability: Formally Verified Contractive Architectures for Neural-Augmented Autoregression},
  year         = {2026},
  howpublished = {alphaXiv AI Track Preprint},
  url          = {https://github.com/murzua7/neural-augmented-ar}
}
```
