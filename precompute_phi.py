"""Precompute D3M's calibration sets Phi with the LITERAL engine (the paper's
algorithm step by step) and store them in results/phi_literal/.

    python precompute_phi.py                    # default plan (below), ~15 min
    python precompute_phi.py --K 5000 --tau 2 --m 100      # one extra combination
    python precompute_phi.py --force            # recompute even if stored

Default plan, in this order:
  1. main grid:      K = 5000, tau = 1, every m in {10, 25, 50, 100, 250, 500}
  2. advanced grid:  K in {10, 5000} x tau in {1, 10} at m = 100
  3. advanced grid at the other m values, while the total stays under --budget-min

For every (K, tau, m):  T = 1000 bootstrap batches of size m from the ID
validation set; for each batch draw K logit vectors per input, temperature
softmax, sample one label per input and draw, DisRate(k), phi = max_k DisRate(k).
Already stored (K, tau, m) are skipped, so an interrupted run resumes.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import experiments as E, phi_store   # noqa: E402
from src.d3m import D3M   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "results", "checkpoints", "model_seed0.pt")
MAIN = (5000, 1.0)
ADVANCED = [(10, 1.0), (10, 10.0), (5000, 10.0)]


def default_plan():
    plan = [(*MAIN, m) for m in E.M_GRID]
    plan += [(K, tau, 100) for K, tau in ADVANCED]
    plan += [(K, tau, m) for K, tau in ADVANCED for m in E.M_GRID if m != 100]
    return plan


def calibrate_literal(setup, K, tau, m, T=1000):
    """One literal calibration. Seed depends only on (model seed, m), so a
    resumed run gives the same Phi as an uninterrupted one."""
    seed = setup.seed * 100_000 + m
    mon = D3M(setup.model.logit_dist, K=K, temperature=tau, T=T, seed=seed, engine="literal")
    Phi = mon.calibrate(setup.X_val, m)
    return np.rint(Phi * m).astype(int).tolist(), seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="*")
    ap.add_argument("--tau", type=float, nargs="*")
    ap.add_argument("--m", type=int, nargs="*")
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--budget-min", type=float, default=30.0,
                    help="default plan: do not START a job that would end after this many minutes")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    if args.K or args.tau or args.m:
        plan = [(K, tau, m) for K in (args.K or [MAIN[0]]) for tau in (args.tau or [MAIN[1]])
                for m in (args.m or E.M_GRID)]
        budget = float("inf")
    else:
        plan, budget = default_plan(), args.budget_min * 60

    setup = E.load_or_build_setup(0, CKPT)
    fp = phi_store.fingerprint(setup)
    os.makedirs(phi_store.PHI_DIR, exist_ok=True)
    log = open(os.path.join(phi_store.PHI_DIR, "precompute_log.txt"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n"); log.flush()

    say(f"=== precompute_phi.py  {time.strftime('%Y-%m-%d %H:%M')}  torch threads {torch.get_num_threads()}")
    t_all = time.perf_counter()
    rate = None   # seconds per (m * K) unit, measured on the first job
    for K, tau, m in plan:
        d = phi_store.load(K, tau)
        if d is not None and not phi_store.same_model(d["model"], fp):
            if not args.force:
                sys.exit(f"{phi_store.fname(K, tau)} was computed with a different model; use --force")
            d = None
        if d is not None and str(m) in d["m"] and not args.force:
            say(f"skip  K={K:<5d} tau={tau:<4g} m={m:<4d} (stored)")
            continue
        est = rate * m * K * args.T / 1000 if rate else 0.0
        if time.perf_counter() - t_all + est > budget:
            say(f"stop  K={K:<5d} tau={tau:<4g} m={m:<4d} would exceed the budget (est. {est:.0f} s)")
            continue
        t0 = time.perf_counter()
        counts, seed = calibrate_literal(setup, K, tau, m, args.T)
        secs = time.perf_counter() - t0
        if K >= 1000:
            rate = secs / (m * K * args.T / 1000)
        d = d or {"K": K, "tau": tau, "T": args.T, "engine": "literal", "model": fp, "m": {}}
        d["m"][str(m)] = {"counts": counts, "secs": round(secs, 2), "seed": seed}
        phi_store.save(d)
        Phi = np.array(counts) / m
        say(f"done  K={K:<5d} tau={tau:<4g} m={m:<4d} {secs:7.1f} s   "
            f"mean phi {Phi.mean():.4f}   0.9-quantile {np.quantile(Phi, 0.9):.4f}")
    say(f"TOTAL {time.perf_counter() - t_all:.1f} s")


if __name__ == "__main__":
    main()
