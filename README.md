# d3m_monitor: does a label-free monitor alarm only when the model gets worse?

A small, CPU-only study and interactive demo of

> Nguyen, Shui, Giri, Arya, Verma, Razak, Krishnan. *Reliably Detecting Model Failures in Deployment Without Labels.* NeurIPS 2025. [arXiv:2506.05047](https://arxiv.org/abs/2506.05047) · [official code](https://github.com/teivng/d3m)

It was built for the MLOps slot of the Applied Deep Learning course (TH Ingolstadt).

**The idea in one chain.**
1. A deployed model meets shifted data and has no labels to check itself against.
2. Classic drift tests (a KS test on inputs, or BBSD on predicted probabilities) alarm on *every* change.
3. D3M (Disagreement-Driven Deterioration Monitoring) instead asks: "do plausible alternative models disagree with the deployed model on this batch more than they usually do?"
4. If yes, it raises an alarm. The goal is to alarm on harmful shifts and stay quiet on harmless ones.

This project re-implements D3M's Calibrate and Deploy stages in about 150 lines of PyTorch and NumPy, on top of a VBLL base model. It tests D3M on a 2-D problem whose true labelling rule is known, so every shift can be checked against the model's *true* accuracy. It compares D3M with a KS test, BBSD and a label-using oracle.

The verdict, results and critical assessment are in **[FEASIBILITY_REPORT.md](FEASIBILITY_REPORT.md)**. For the talk: **[TALK_CHEATSHEET.md](TALK_CHEATSHEET.md)** (one page) and **[PAPER_CHECKS.md](PAPER_CHECKS.md)** (where each criticism of the paper comes from, with page numbers and quotes).

## Setup (Windows PowerShell)

Keep the virtual environment **outside OneDrive**, because sync breaks venvs.

```powershell
py -3.12 -m venv C:\Users\aisha\venvs\d3m
C:\Users\aisha\venvs\d3m\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m ipykernel install --user --name d3m --display-name "Python (d3m)"
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. On Colab, `pip install vbll` is enough, because torch, numpy, scipy, matplotlib and ipywidgets are preinstalled.

## How to run

All commands are run from the repository root with the venv active.

| What | Command | Time on the test laptop* |
|---|---|---|
| Unit tests | `python -m pytest -q tests` | about 50 s (18 tests) |
| All experiments E1–E7 (5 seeds, exact engine) | `python run_spike.py` | 21.9 min (measured) |
| Quick smoke run (2 seeds, small R) | `python run_spike.py --quick` (overwrites `results/`) | about 4 min |
| Redraw the averaged figures from the saved JSON | `python run_spike.py --replot` | a few seconds |
| Tables used in the report | `python summarize_results.py > results/tables.md` | < 1 s |
| **Precompute Φ for the notebook (literal engine)** | `python precompute_phi.py` | 13.8 min for the full grid (7.3 min of it for the main grid) |
| One extra (K, τ, m) combination | `python precompute_phi.py --K 1000 --tau 2 --m 100` | about 0.45 ms × m × K/5000 per round, × 1000 rounds |
| Literal vs exact engine check | `python compare_engines.py` | about 2 min |
| Numbers for the talk cheat sheet | `python cheatsheet_numbers.py` | about 5 min |
| Interactive demo | `jupyter lab demo.ipynb` (kernel "Python (d3m)") | start-up < 1 s; each main-view interaction 0.4–0.7 s (about 3 s the first time a new τ is drawn); Panel B about 30 s; whole notebook about 1.5 min |

\*Intel i5-7200U (2 cores, 2017 laptop), PyTorch CPU build, 2 threads.

**Order on a fresh machine:** `run_spike.py` (trains and saves the model checkpoint) → `precompute_phi.py` → open the notebook. The precomputed Φ files are only valid for the trained model they were computed with. Each file stores a fingerprint of that model, and the notebook prints "stored literal Phi matches this model: True/False" at start-up. If it says False, run `python precompute_phi.py --force`.

`run_spike.py` writes `results/spike_results.json` (all numbers), `results/figures/*.png` and `results/checkpoints/model_seed0.pt`. The checkpoint is git-ignored; the notebook loads it if it exists and otherwise trains the model in about 15–60 s.

### What is precomputed (`results/phi_literal/`)

`precompute_phi.py` runs D3M's Calibrate stage with the **literal engine**, the paper's algorithm step by step: T = 1000 bootstrap batches; per batch, K logit draws per input, temperature softmax, one sampled label per input and draw, DisRate(k), φ = max over k. It stores one JSON file per (K, τ) with the integer counts j (φ = j/m exactly) for every m.

| K | τ | m | why |
|---|---|---|---|
| 5000 | 1 | 10, 25, 50, 100, 250, 500 | main view (the paper's settings) |
| 10 | 1 | all six | Advanced: "K moves both sides of the test" |
| 10 | 10 | all six | Advanced |
| 5000 | 10 | all six | Advanced and presenter step 5 (τ = 10) |

If you pick a combination that is not stored, the notebook says so and prints the command to compute it. It never switches engines on its own.

### Notebook layout

1. **Start-up**: loads the model and checks the stored Φ against it.
2. **How D3M works**, and the disagreement map (literal Monte Carlo estimate of p(x)).
3. **Main view.** Controls: shift (6 plain-language options), strength s, batch size m, level α, tie rule (official ≥ / random tie-break). Below the plot is a one-line status, e.g. "True accuracy 0.71 (−14 points, harmful). KS: ALARM. BBSD: ALARM. D3M: no alarm (φ̃ = 0.410 < threshold 0.440)." **Advanced** (collapsed): K, τ, batch seed, and the "fast equivalent (exact engine)" checkbox, off by default.
4. **Presenter sequence**: five buttons (borderline → easier → bend → lucky bend → τ = 10). Each sets all controls in one click.
5. **Fallback cell**: the same function with plain variables, for when widgets do not render.
6. **Why the fast equivalent is the same**: a plain-language note.
7. **Panel B** (alarm rate vs m) and **Panel C** (60-day timeline), both with the literal engine.
8. Stored 5-seed figures and a summary.

## Project structure

```
d3m_monitor/
├── FEASIBILITY_REPORT.md   verdict, corrections, results, Q&A preparation (+ "Update: presentation setup")
├── TALK_CHEATSHEET.md      one page for the talk: stages, controls, six Q&A answers
├── PAPER_CHECKS.md         each criticism of the paper with page number and quote
├── README.md
├── demo.ipynb              main view (live, literal engine), presenter sequence, Panels B and C
├── run_spike.py            runs E1–E7 (exact engine), times them, saves JSON + figures
├── precompute_phi.py       literal-engine Φ for the notebook -> results/phi_literal/
├── compare_engines.py      literal vs exact: quantiles, ID FPR -> results/engine_comparison.md
├── cheatsheet_numbers.py   the Q&A numbers on the live setup -> results/cheatsheet_numbers.json
├── summarize_results.py    turns the JSON into the Markdown tables of the report
├── requirements.txt
├── src/
│   ├── data.py             2-D problem, known labelling rule, 5 shift types
│   ├── model_vbll.py       MLP feature extractor + vbll.DiscClassification (as in the official code)
│   ├── d3m.py              D3M Calibrate/Deploy, written from scratch (literal + exact engine)
│   ├── phi_store.py        save/load the precomputed Φ (+ model fingerprint)
│   ├── live.py             notebook controls, status line, presenter presets, Panels B/C
│   ├── baselines.py        KS (Bonferroni), BBSD, oracle
│   ├── experiments.py      E1–E7 and the notebook helpers
│   └── plots.py            all figures
├── tests/test_d3m.py       shapes, exactness of the fast engine, FPR ≈ alpha, determinism
├── tests/test_stored_phi.py  stored literal Φ vs the exact engine on the real model
└── results/
    ├── spike_results.json, tables.md, run_spike.log
    ├── phi_literal/        precomputed literal-engine Φ (JSON, one file per K and τ) + log
    ├── engine_comparison.{json,md}, cheatsheet_numbers.json
    ├── figures/            all plots used in the report
    └── checkpoints/        (git-ignored) trained model for the notebook
```

## What is computed by hand and what comes from a library

- **From a library:** the VBLL layer (`vbll.DiscClassification`, the same package and settings as the official code), the KS test (`scipy.stats.ks_2samp`), and PyTorch and NumPy basics.
- **Written here:** the D3M algorithm itself. That covers pseudo-labels, posterior logit draws, the temperature-scaled softmax, categorical label sampling, disagreement rates, the max over K, bootstrap calibration of Φ and the quantile test. It also covers the exact fast engine (Poisson-binomial distribution and max-of-K sampling), the BBSD wrapper, the data generator and all experiments.

## AI use statement

*(Placeholder: to be completed by the author.)* Describe which parts were produced with AI assistance (e.g. code drafting, reading the official code, report drafting), what you checked or changed yourself, and how you verified the results.
