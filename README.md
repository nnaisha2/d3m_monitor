# d3m_monitor: does a label-free monitor alarm only when the model gets worse?

A study and interactive demo of

> Nguyen, Shui, Giri, Arya, Verma, Razak, Krishnan. *Reliably Detecting Model Failures in Deployment Without Labels.* NeurIPS 2025.
- [arXiv:2506.05047](https://arxiv.org/abs/2506.05047)
- [official d3m github](https://github.com/teivng/d3m)


## D3M's idea

1. A deployed model meets shifted data and has no labels to check itself against.
2. Classic drift tests alarm on *every* change.
3. D3M (**Disagreement-Driven Deterioration Monitoring**) instead asks: "do plausible alternative models disagree with the deployed model on this batch more than they usually do?"
4. If yes, it raises an alarm. The goal is to alarm on harmful shifts and stay quiet on harmless ones.

It works in three stages:

1. **Train**: The model's last layer is Bayesian (VBLL). For each input it produces a distribution over class scores, not a single score. The deployed prediction is the mean.
2. **Calibrate** (before deployment, on clean validation data):
   - Take a batch of m normal inputs.
   - Draw K = 5000 random versions of the scores and sample a label from each.
   - Count what share of the labels disagree with the deployed model's prediction, and keep the largest share over the K draws. That number is φ.
   - Repeat this for 1000 batches. The 1000 values of φ form Φ, the histogram of "normal disagreement".
3. **Deploy**: Compute φ̃ on the new batch in exactly the same way. Alarm if φ̃ ≥ the (1−α)-quantile of Φ. With α = 0.1, the threshold is the 90th percentile.

This project re-implements D3M's Calibrate and Deploy stages using PyTorch and NumPy, on top of a VBLL base model.
- It tests D3M on a 2-D problem whose true labelling rule is known, so every shift can be checked against the model's *true* accuracy.
- It compares D3M with a KS test, BBSD and a label-using oracle.
- φ is computed in two equivalent ways ("engines"). The **literal engine** follows the paper step by step with real random draws; it is slow, so the notebook uses stored results. The **exact engine** gets the same distribution of φ mathematically, much faster; the experiments use it. `compare_engines.py` checks that they agree.
> KS test: compares each input feature's distribution on the new batch with the reference data.
BBSD (Black-Box Shift Detection): runs the same kind of test on the model's predicted probabilities instead of the raw inputs.


## Quick start

You need **Python 3.12** and about 1 GB of free disk space (mostly PyTorch).

```bash
git clone https://github.com/nnaisha2/d3m_monitor.git
cd d3m_monitor
python3.12 -m venv .venv            # Windows: py -3.12 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only build, much smaller
pip install -r requirements.txt jupyterlab
jupyter lab demo.ipynb
```

Run all cells. The precomputed Φ files are already in the repository; the trained model is not, so the first start-up trains it (about a minute). If the notebook prints `stored literal Phi matches this model: False` (another machine can train a slightly different model), run `python precompute_phi.py --force` once (about 15 min) and restart it.

### Presenter page

`app.py` is a simpler version of the notebook's main view, made for a talk. It shows 3 cases, one button each:

1. **Borderline (harmful)**: more borderline cases; accuracy drops and all three detectors alarm.
2. **Easier (harmless)**: clearer cases; accuracy rises, KS and BBSD alarm, D3M stays quiet.
3. **Bend (harmful)**: data moves where the model is confidently wrong; KS alarms, D3M stays quiet.

Under the buttons is a shift strength slider s (0 to 1). Four cards show the truth and each detector's verdict (ALARM or quiet, ✓ or ✗ for a right or wrong call), and one figure shows the batch on the map and D3M's score against its threshold. A collapsed box gives the alarm rates over 200 batches.

Everything else is in the collapsed **Advanced (for Q&A)** box in the sidebar: the other shifts (no change, lucky bend, inside the training region), batch size m, level α, tie rule, K, temperature τ (with a τ = 10 shortcut), batch seed and the exact engine.

The page uses the same model, stored Φ and code as the notebook, so both give the same numbers for the same settings; only the drawing is simpler (`presenter_plots.py`). `python presenter_plots.py` regenerates the setup figure `results/figures/e1_disagreement_map.png` with the 3 talk shifts labelled.

```bash
python -m streamlit run app.py      # opens http://localhost:8501; stop with Ctrl + C
```

## Reproducing the full study

Run from the repository root with the venv active. Times are rough, measured on a 2-core laptop CPU.

| What | Command | Time |
|---|---|---|
| Unit tests | `python -m pytest -q tests` | ~1 min |
| All experiments E1–E7 (5 seeds) | `python run_spike.py` | ~20 min |
| Quick smoke run (2 seeds; overwrites `results/`) | `python run_spike.py --quick` | ~4 min |
| Precompute Φ for the notebook | `python precompute_phi.py` | ~15 min |
| Literal vs exact engine check | `python compare_engines.py` | ~2 min |
| Alarm rates over 200 batches for the demo settings (read by the notebook and `app.py`) | `python presenter_rates.py` | ~3 min |

`run_spike.py` writes all numbers to `results/spike_results.json`, the figures to `results/figures/`, and the trained model to `results/checkpoints/` (git-ignored). After retraining, run `python precompute_phi.py --force` and then `python presenter_rates.py`, because the stored Φ only matches the model it was computed with. Φ is stored in `results/phi_literal/` for the settings the notebook offers; if you pick one that is missing, the notebook prints the command to compute it.

## What is computed by hand and what comes from a library

- **From a library:** the VBLL layer (`vbll.DiscClassification`, the same package and settings as the official code), the KS test (`scipy.stats.ks_2samp`), and PyTorch and NumPy basics.
- **Written here:** the D3M algorithm itself (posterior logit draws, temperature softmax, label sampling, disagreement rates, max over K, bootstrap calibration of Φ, quantile test), the exact fast engine, the BBSD wrapper, the data generator and all experiments.
