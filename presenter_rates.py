"""Alarm rates over many batches for the settings shown in the live demo.

One click in the notebook or app tests a single batch, which can be lucky.
This script repeats each demo setting on R = 200 batches and saves every
detector's alarm rate.  It uses the same setup as the demo (model seed 0,
literal engine, stored Phi), so the rates match what the screen shows.
app.py and demo.ipynb read the saved file.  Re-run it after retraining.

    python presenter_rates.py      # ~3 min; writes results/presenter_rates.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import experiments as E, live   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R, ALPHA = 200, 0.1


def main():
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    st = E.load_or_build_setup(0, os.path.join(HERE, "results", "checkpoints", "model_seed0.pt"))
    demo = live.LiveDemo(st)
    t_all = time.perf_counter()

    def rates(kind, s, m=100, K=5000, tau=1.0, seed=0):
        mon, msg = demo.monitor(K, tau, m)
        if mon is None:
            raise RuntimeError(msg)
        Xs, ys = E.draw_batches(kind, s, m, R, np.random.default_rng(seed))
        r = E.detect(st, mon, Xs, ys, ALPHA)
        r.update(acc=E.population_accuracy(st, kind, s), id_phi_mean=float(mon.Phi[m].mean()),
                 m=m, K=K, tau=tau, kind=kind, s=s)
        print(f"{kind:22s} s={s:<4g} m={m:<4d} K={K:<5d} tau={tau:<4g} acc {r['acc']:.3f}  "
              f"thr {r['threshold']:.3f}  phi~ {r['phi_mean']:.3f}  D3M {r['d3m']:.2f} (fix {r['d3m_tiefix']:.2f})  "
              f"KS {r['ks']:.2f}  BBSD {r['bbsd']:.2f}", flush=True)
        return r

    out = {"R": R, "alpha": ALPHA, "engine": "literal", "model_seed": 0}
    out["Q1"] = [rates("harmful_boundary", 0.75, m=100), rates("harmful_boundary", 0.75, m=50),
                 rates("harmful_boundary", 0.75, m=10)]
    out["Q2"] = [rates("harmful_boundary", 0.75, tau=1.0), rates("harmful_boundary", 0.75, tau=10.0),
                 rates("none", 0.0, tau=10.0)]
    out["Q3"] = [rates("harmful_boundary", 0.75, K=10), rates("none", 0.0, K=10), rates("none", 0.0, K=5000)]
    out["Q4"] = [rates("harmless_easier", 0.25), rates("harmless_easier", 0.75)]
    out["Q5"] = [rates("harmful_extrapolation", 1.0), rates("harmful_extrapolation", 0.75, m=100),
                 rates("harmful_extrapolation", 0.75, m=500), rates("harmless_luck", 1.0),
                 rates("harmless_luck", 0.75)]
    out["Q6"] = [rates("none", 0.0, m=100, seed=6), rates("none", 0.0, m=25, seed=6)]
    out["presenter"] = [rates("harmful_boundary", 0.5), rates("harmless_easier", 0.5),
                        rates("harmful_extrapolation", 0.75), rates("harmless_luck", 0.75),
                        rates("harmful_boundary", 0.5, tau=10.0)]
    out["secs"] = time.perf_counter() - t_all
    with open(os.path.join(HERE, "results", "presenter_rates.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"total {out['secs']:.0f} s")


if __name__ == "__main__":
    main()
