"""The precomputed literal-engine Phi (results/phi_literal/) must match the exact
engine on the real trained model.  Skipped if precompute_phi.py has not been
run or the model checkpoint is missing.   Run:  python -m pytest -q tests

Tolerances: two independent calibrations with T = 1000 rounds differ by
sampling noise only.  For the largest gap between two empirical CDFs with
T = 1000 values each, the 99.9 % level is about 1.95 * sqrt(2 / 1000) = 0.087;
we allow 0.10.  Means: sd of a mean of 1000 values is < 0.003; we allow 0.01.
The 0.9-quantile (the alpha = 0.1 threshold) may differ by one step 1/m.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import experiments as E, phi_store  # noqa: E402

CKPT = os.path.join(HERE, "results", "checkpoints", "model_seed0.pt")


@pytest.fixture(scope="module")
def setup():
    if not os.path.exists(CKPT) or phi_store.load(5000, 1.0) is None:
        pytest.skip("run run_spike.py and precompute_phi.py first")
    st = E.load_or_build_setup(0, CKPT)
    if not phi_store.same_model(phi_store.load(5000, 1.0)["model"], phi_store.fingerprint(st)):
        pytest.skip("stored Phi belongs to a different trained model")
    return st


def _cdf_gap(a, b):
    v = np.union1d(a, b)
    return np.max(np.abs((a[:, None] <= v).mean(0) - (b[:, None] <= v).mean(0)))


@pytest.mark.parametrize("K,tau", [(5000, 1.0), (10, 1.0), (10, 10.0), (5000, 10.0)])
def test_literal_phi_matches_exact_engine(setup, K, tau):
    d = phi_store.load(K, tau)
    if d is None:
        pytest.skip(f"K={K}, tau={tau} not precomputed")
    for m in phi_store.available(K, tau):
        lit = phi_store.phi_array(d, m)
        exa = E.make_monitor(setup, K=K, temperature=tau).calibrate(setup.X_val, m)
        assert len(lit) == 1000
        assert np.allclose(lit * m, np.rint(lit * m))                 # values are j/m
        assert abs(lit.mean() - exa.mean()) < 0.01, (K, tau, m)
        assert abs(np.quantile(lit, 0.9) - np.quantile(exa, 0.9)) <= 1.0 / m + 1e-9, (K, tau, m)
        assert _cdf_gap(lit, exa) < 0.10, (K, tau, m)
