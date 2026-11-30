"""Precomputed calibration sets Phi (literal engine), stored on disk.

One JSON file per (K, tau) in results/phi_literal/, e.g. K5000_tau1.json:

    {"K": 5000, "tau": 1.0, "T": 1000, "engine": "literal",
     "model": {"seed": 0, "mu_mean": ..., "var_mean": ...},   # fingerprint
     "m": {"100": {"counts": [43, 45, ...], "secs": 38.2, "seed": 100}, ...}}

Why integer counts?  phi = (number of disagreements of the best draw) / m, so
phi only takes the values j/m.  Storing j instead of a float keeps every value
exact, which matters because the alarm rule 'phi >= threshold' compares
values that are often exactly equal (ties).

The fingerprint records the mean logit mean and mean logit variance of the
trained model on the validation set.  If the notebook loads a different model
(e.g. the checkpoint was retrained on another machine), it warns.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHI_DIR = os.path.join(HERE, "results", "phi_literal")


def fname(K, tau):
    return os.path.join(PHI_DIR, f"K{K}_tau{tau:g}.json")


def fingerprint(setup):
    mu, var = setup.model.logit_dist(setup.X_val)
    return {"seed": setup.seed, "mu_mean": float(mu.double().mean()),
            "var_mean": float(var.double().mean())}


def same_model(fp_a, fp_b, tol=1e-4):
    return (fp_a["seed"] == fp_b["seed"]
            and abs(fp_a["mu_mean"] - fp_b["mu_mean"]) < tol
            and abs(fp_a["var_mean"] - fp_b["var_mean"]) < tol)


def load(K, tau):
    """The stored dict for (K, tau), or None if the file does not exist."""
    f = fname(K, tau)
    if not os.path.exists(f):
        return None
    with open(f) as fh:
        return json.load(fh)


def save(d):
    os.makedirs(PHI_DIR, exist_ok=True)
    tmp = fname(d["K"], d["tau"]) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=0)
    os.replace(tmp, fname(d["K"], d["tau"]))   # never leave a half-written file


def phi_array(d, m):
    """Phi values (float, exactly j/m) for batch size m, or None if not stored."""
    e = d["m"].get(str(m)) if d else None
    return None if e is None else np.asarray(e["counts"], dtype=np.int64) / m


def available(K, tau):
    """Batch sizes m that are precomputed for (K, tau)."""
    d = load(K, tau)
    return sorted(int(m) for m in d["m"]) if d else []
