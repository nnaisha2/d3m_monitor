"""Do the literal and the exact engine give the same D3M?

For every batch size m (K = 5000, tau = 1, T = 1000, model seed 0):
  1. Phi from the literal engine (stored by precompute_phi.py) vs a fresh
     exact-engine calibration: mean, 0.5 / 0.9 / 0.95 quantiles, and the
     largest gap between the two cumulative distributions ("CDF gap").
  2. As a yardstick for that gap: two exact calibrations with different seeds.
     If literal-vs-exact is about as close as exact-vs-exact, the two engines
     differ only by sampling noise.
  3. ID false positive rate at alpha = 0.1 on R fresh ID batches, each engine
     scoring with its own Phi (official '>=' rule and random tie-break).
Also compares the stored advanced-grid combinations at m = 100.

    python compare_engines.py          # ~3 min; writes results/engine_comparison.{json,md}
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import experiments as E, phi_store   # noqa: E402
from src.d3m import D3M   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
QS = (0.5, 0.9, 0.95)
ALPHA = 0.1


def cdf_gap(a, b):
    """Largest difference between the empirical CDFs of a and b."""
    v = np.union1d(a, b)
    return float(np.max(np.abs((a[:, None] <= v).mean(0) - (b[:, None] <= v).mean(0))))


def summary(Phi):
    return {"mean": float(Phi.mean()), **{f"q{q}": float(np.quantile(Phi, q)) for q in QS}}


def main(R=300):
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    st = E.load_or_build_setup(0, os.path.join(RES, "checkpoints", "model_seed0.pt"))
    rng = np.random.default_rng(12345)
    out = {"R": R, "alpha": ALPHA, "main": {}, "advanced": {}}
    t_all = time.perf_counter()
    d_main = phi_store.load(5000, 1.0)
    for m in E.M_GRID:
        lit_Phi = phi_store.phi_array(d_main, m)
        lit = D3M(st.model.logit_dist, K=5000, temperature=1.0, T=1000, seed=1, engine="literal")
        lit.Phi[m] = lit_Phi
        exa = E.make_monitor(st)                                   # exact, seed 0
        exa2 = E.make_monitor(st, seed=7)                          # exact, other seed
        exa.calibrate(st.X_val, m); exa2.calibrate(st.X_val, m)
        Xs = np.stack([E.data.sample_id(m, rng) for _ in range(R)])
        t0 = time.perf_counter()
        phi_lit = lit.score_many(Xs)
        lit_secs = time.perf_counter() - t0
        phi_exa = exa.score_many(Xs)
        row = {"literal": summary(lit_Phi), "exact": summary(exa.Phi[m]),
               "cdf_gap_literal_vs_exact": cdf_gap(lit_Phi, exa.Phi[m]),
               "cdf_gap_exact_vs_exact": cdf_gap(exa2.Phi[m], exa.Phi[m]),
               "fpr_official_literal": float(np.mean(phi_lit >= lit.threshold(m, ALPHA))),
               "fpr_official_exact": float(np.mean(phi_exa >= exa.threshold(m, ALPHA))),
               "fpr_tiefix_literal": float(np.mean(lit.p_value(phi_lit, m) <= ALPHA)),
               "fpr_tiefix_exact": float(np.mean(exa.p_value(phi_exa, m) <= ALPHA)),
               "literal_score_secs_per_batch": lit_secs / R}
        out["main"][m] = row
        print(f"m={m:4d}  thr lit {row['literal']['q0.9']:.3f} exa {row['exact']['q0.9']:.3f}  "
              f"gap {row['cdf_gap_literal_vs_exact']:.3f} (exact-exact {row['cdf_gap_exact_vs_exact']:.3f})  "
              f"FPR lit {row['fpr_official_literal']:.2f} exa {row['fpr_official_exact']:.2f}", flush=True)
    for K, tau in [(10, 1.0), (10, 10.0), (5000, 10.0)]:
        d = phi_store.load(K, tau)
        lit_Phi = phi_store.phi_array(d, 100)
        if lit_Phi is None:
            continue
        exa = E.make_monitor(st, K=K, temperature=tau)
        exa.calibrate(st.X_val, 100)
        out["advanced"][f"K={K}, tau={tau:g}"] = {
            "literal": summary(lit_Phi), "exact": summary(exa.Phi[100]),
            "cdf_gap_literal_vs_exact": cdf_gap(lit_Phi, exa.Phi[100])}
    out["secs"] = time.perf_counter() - t_all
    with open(os.path.join(RES, "engine_comparison.json"), "w") as f:
        json.dump({k: ({str(a): b for a, b in v.items()} if isinstance(v, dict) else v)
                   for k, v in out.items()}, f, indent=1)
    md = table(out)
    with open(os.path.join(RES, "engine_comparison.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"total {out['secs']:.0f} s")


def table(out):
    L = [f"Literal vs exact engine (model seed 0, K = 5000, tau = 1, T = 1000; "
         f"FPR on {out['R']} fresh ID batches, alpha = {out['alpha']})", "",
         "| m | mean Φ lit / exact | 0.9-quantile (threshold) lit / exact | 0.95-quantile lit / exact "
         "| CDF gap lit vs exact (exact vs exact) | ID FPR official ≥, lit / exact | ID FPR tie-break, lit / exact |",
         "|---|---|---|---|---|---|---|"]
    for m, r in out["main"].items():
        L.append(f"| {m} | {r['literal']['mean']:.3f} / {r['exact']['mean']:.3f} "
                 f"| {r['literal']['q0.9']:.3f} / {r['exact']['q0.9']:.3f} "
                 f"| {r['literal']['q0.95']:.3f} / {r['exact']['q0.95']:.3f} "
                 f"| {r['cdf_gap_literal_vs_exact']:.3f} ({r['cdf_gap_exact_vs_exact']:.3f}) "
                 f"| {r['fpr_official_literal']:.2f} / {r['fpr_official_exact']:.2f} "
                 f"| {r['fpr_tiefix_literal']:.2f} / {r['fpr_tiefix_exact']:.2f} |")
    if out["advanced"]:
        L += ["", "Advanced grid, m = 100:", "",
              "| setting | mean Φ lit / exact | 0.9-quantile lit / exact | CDF gap |", "|---|---|---|---|"]
        for k, r in out["advanced"].items():
            L.append(f"| {k} | {r['literal']['mean']:.3f} / {r['exact']['mean']:.3f} "
                     f"| {r['literal']['q0.9']:.3f} / {r['exact']['q0.9']:.3f} | {r['cdf_gap_literal_vs_exact']:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
