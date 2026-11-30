"""The experiments E1-E7 (run by run_spike.py; parts are also used by the notebook).

Each experiment uses one Setup (one trained model, i.e. one seed) and returns
plain numbers, so the results can be saved and plotted.

The key number is the ALARM RATE: out of R new batches, the fraction that
raised an alarm.
  * On a harmful shift we WANT alarms: the alarm rate is the detection rate
    (TPR, true positive rate).  Higher is better.
  * With no shift or a harmless shift we do NOT want alarms: the alarm rate is
    the false alarm rate (FPR, false positive rate).  Lower is better.
A shift counts as harmful if the model's true accuracy drops by more than
HARM_DROP (5 points).  This is measured, not assumed from the shift's name.

  E1: how the model's uncertainty behaves on each shift (no alarms yet)
  E2: false alarms with no shift, for every batch size m and level alpha
  E3: alarm rate vs shift strength s
  E4: alarm rate vs batch size m
  E5: how D3M's settings (K, tau, ...) change the results
  E6: how long each step takes (is a live demo possible?)
  E7: a 60-day story: one batch per day while the data slowly shifts
"""
import io
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import baselines, data
from .d3m import D3M
from .model_vbll import train_vbll

M_GRID = (10, 25, 50, 100, 250, 500)   # batch sizes m that are tried
STRENGTHS = (0.25, 0.5, 0.75, 1.0)     # shift strengths s that are tried
ALPHAS = (0.01, 0.05, 0.1, 0.2)        # alarm levels alpha that are tried
D3M_DEFAULTS = dict(K=5000, T=1000, temperature=1.0)   # paper: K=5000, |Phi|=1000, tau=1 (UCI)
HARM_DROP = 0.05       # an accuracy drop of more than 5 points counts as harmful
POP_N = 20000          # dots used to measure the true accuracy under a shift


@dataclass
class Setup:
    """Everything about one trained model (one seed)."""
    seed: int
    model: object
    train_secs: float        # how long training took
    X_val: np.ndarray        # validation dots (D3M calibration, KS/BBSD reference)
    P_val: np.ndarray        # model probabilities on X_val (BBSD reference)
    id_acc: float            # true accuracy on normal (unshifted) data


def build_setup(seed, **model_kw):
    """Make the data for this seed, train the model, measure its normal accuracy."""
    torch.manual_seed(seed)
    X_tr, y_tr, X_val, _ = data.make_splits(seed)
    model, secs = train_vbll(X_tr, y_tr, seed, **model_kw)
    X_id = data.sample_id(POP_N, np.random.default_rng(seed + 10_000))
    return Setup(seed, model, secs, X_val, model.predict_proba(X_val),
                 data.expected_accuracy(X_id, model.predict(X_id)))


def make_monitor(setup, **kw):
    """A D3M monitor for this model (paper settings unless overridden in kw)."""
    return D3M(setup.model.logit_dist, **{"seed": setup.seed, **D3M_DEFAULTS, **kw})


def population_accuracy(setup, kind, s):
    """The model's true accuracy under shift (kind, s), measured on 20000 dots."""
    rng = np.random.default_rng(setup.seed + 20_000)
    X = data.apply_shift(data.sample_id(POP_N, rng), kind, s)
    return data.expected_accuracy(X, setup.model.predict(X))


def draw_batches(kind, s, m, R, rng):
    """R new batches of m dots, moved by shift (kind, s), plus their true labels.
    Returns dots [R, m, 2] and labels [R, m]."""
    Xs = np.stack([data.apply_shift(data.sample_id(m, rng), kind, s) for _ in range(R)])
    ys = np.stack([data.sample_labels(X, rng) for X in Xs])
    return Xs, ys


def detect(setup, mon, Xs, ys, alpha, baselines_too=True):
    """Run every detector on the batches and return each one's alarm rate.
    mon must be calibrated first.  Keys: d3m (official rule), d3m_tiefix
    (tie-break fix), ks, bbsd, oracle; also phi_mean (average phi~) and
    threshold (D3M's alarm line)."""
    m = Xs.shape[1]
    phis = mon.score_many(Xs)
    thr = mon.threshold(m, alpha)
    out = {"d3m": float(np.mean(phis >= thr)), "phi_mean": float(phis.mean()),
           "threshold": thr,
           "d3m_tiefix": float(np.mean(mon.p_value(phis, m) <= alpha))}
    if baselines_too:
        ks, bb, orc = [], [], []
        for X, y in zip(Xs, ys):
            ks.append(baselines.ks_features(setup.X_val, X, alpha)[1])
            P = setup.model.predict_proba(X)
            bb.append(baselines.bbsd(setup.P_val, P, alpha)[1])
            orc.append(baselines.oracle(y, P.argmax(1), setup.id_acc, HARM_DROP)[1])
        out.update(ks=float(np.mean(ks)), bbsd=float(np.mean(bb)), oracle=float(np.mean(orc)))
    return out


# --------------------------------------------------------------------- E1
def e1_sanity(setup, temperature=1.0):
    """E1: before any alarms, look at the model itself on each shift (s = 1).

    For each shift: the true accuracy; how far the dots are from the model's
    line (mean |logit gap|); how unsure the model is about that gap (mean
    posterior std); and the average disagreement chance p_i, with and without
    the coin flip.
    """
    from .d3m import disagreement_prob
    out = {"id_acc": setup.id_acc, "train_secs": setup.train_secs, "conditions": {}}
    rng = np.random.default_rng(setup.seed + 1)
    for kind in data.SHIFT_KINDS:
        s = 0.0 if kind == "none" else 1.0
        X = data.apply_shift(data.sample_id(5000, rng), kind, s)
        mu, var = setup.model.logit_dist(X)
        out["conditions"][kind] = {
            "acc": population_accuracy(setup, kind, s),
            "mean_abs_gap": float((mu[:, 1] - mu[:, 0]).abs().mean()),
            "mean_gap_std": float(var.sum(1).sqrt().mean()),
            "p_dis_sampled": float(disagreement_prob(mu, var, 0, temperature, None, True).mean()),
            "p_dis_argmax": float(disagreement_prob(mu, var, 0, temperature, None, False).mean()),
        }
    return out


# --------------------------------------------------------------------- E2
def e2_no_shift(setup, mon, R=500):
    """E2: false alarms with NO shift, for every batch size m and level alpha.
    Compares the official rule (>=), the strict rule (>) and the tie-break
    fix, and measures how much of Phi sits at or above the threshold
    (ties, because phi can only be j/m)."""
    rng = np.random.default_rng(setup.seed + 2)
    out = {}
    for m in M_GRID:
        if m not in mon.Phi:
            mon.calibrate(setup.X_val, m)
        Xs, ys = draw_batches("none", 0.0, m, R, rng)
        phis = mon.score_many(Xs)
        row = {"distinct_phi_values": int(len(np.unique(mon.Phi[m])))}
        for a in ALPHAS:
            thr = mon.threshold(m, a)
            row[f"fpr_{a}"] = float(np.mean(phis >= thr))
            row[f"fpr_strict_{a}"] = float(np.mean(phis > thr))     # with '>' instead of '>='
            row[f"fpr_tiefix_{a}"] = float(np.mean(mon.p_value(phis, m) <= a))
            row[f"calib_mass_at_or_above_{a}"] = float(np.mean(mon.Phi[m] >= thr))
        if m == 100:   # baselines at the default m, for comparison
            for a in ALPHAS:
                r = detect(setup, mon, Xs[:200], ys[:200], a)
                row[f"ks_fpr_{a}"], row[f"bbsd_fpr_{a}"] = r["ks"], r["bbsd"]
        out[m] = row
    return out


# --------------------------------------------------------------------- E3
def e3_shift_strength(setup, mon, m=100, alpha=0.1, R=200):
    """E3: every detector's alarm rate vs shift strength s, for every shift
    (m = 100, alpha = 0.1)."""
    rng = np.random.default_rng(setup.seed + 3)
    if m not in mon.Phi:
        mon.calibrate(setup.X_val, m)
    out = {}
    for kind in data.SHIFT_KINDS:
        strengths = (0.0,) if kind == "none" else STRENGTHS
        for s in strengths:
            Xs, ys = draw_batches(kind, s, m, R, rng)
            r = detect(setup, mon, Xs, ys, alpha)
            r["acc"] = population_accuracy(setup, kind, s)
            out[f"{kind}|{s}"] = r
    return out


# --------------------------------------------------------------------- E4
def e4_batch_size(setup, mon, s=0.75, alpha=0.1, R=200):
    """E4: every detector's alarm rate vs batch size m, for every shift (s = 0.75)."""
    rng = np.random.default_rng(setup.seed + 4)
    out = {}
    for m in M_GRID:
        if m not in mon.Phi:
            mon.calibrate(setup.X_val, m)
        for kind in data.SHIFT_KINDS:
            s_k = 0.0 if kind == "none" else s
            Xs, ys = draw_batches(kind, s_k, m, R, rng)
            r = detect(setup, mon, Xs, ys, alpha)
            r["acc"] = population_accuracy(setup, kind, s_k)
            out[f"{kind}|{m}"] = r
    return out


# --------------------------------------------------------------------- E5
E5_KINDS = ("none", "harmful_boundary", "harmful_extrapolation", "harmless_easier", "harmless_luck")


def _e5_batches(setup, m, s, R):
    rng = np.random.default_rng(setup.seed + 5)   # same batches for every variant
    return {k: draw_batches(k, 0.0 if k == "none" else s, m, R, rng) for k in E5_KINDS}


def _e5_rates(setup, mon, batches, m, alpha):
    """Calibrate this monitor, then get its D3M alarm rates on the batches."""
    mon.calibrate(setup.X_val, m)
    return {k: detect(setup, mon, Xs, ys, alpha, baselines_too=False)
            for k, (Xs, ys) in batches.items()}


def e5_sensitivity(setup, m=100, s=0.75, alpha=0.1, R=200):
    """E5: change one D3M setting at a time and watch the alarm rates:
    K (number of random versions), tau (temperature), "mean instead of max",
    "no coin flip", and T (number of calibration batches: does the threshold
    wobble?).  The same batches are used for every setting, so differences
    come from the setting only."""
    batches = _e5_batches(setup, m, s, R)
    out = {"K": {}, "temperature": {}, "variant": {}, "T": {}}
    for K in (1, 10, 100, 1000, 5000, 50000):
        out["K"][K] = _e5_rates(setup, make_monitor(setup, K=K), batches, m, alpha)
    for tau in (0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
        out["temperature"][tau] = _e5_rates(setup, make_monitor(setup, temperature=tau), batches, m, alpha)
    out["variant"]["paper (max, sampled labels)"] = out["K"][5000]
    out["variant"]["mean instead of max"] = _e5_rates(
        setup, make_monitor(setup, statistic="mean"), batches, m, alpha)
    out["variant"]["argmax instead of sampled labels"] = _e5_rates(
        setup, make_monitor(setup, sample=False), batches, m, alpha)
    for T in (20, 50, 100, 500, 1000):
        thrs, fprs = [], []
        Xs_id = batches["none"][0]
        for rep in range(20):   # 20 independent calibrations
            mon = make_monitor(setup, T=T, seed=setup.seed * 100 + rep)
            mon.calibrate(setup.X_val, m)
            thrs.append(mon.threshold(m, alpha))
            fprs.append(float(np.mean(mon.score_many(Xs_id) >= thrs[-1])))
        out["T"][T] = {"thr_mean": float(np.mean(thrs)), "thr_std": float(np.std(thrs)),
                       "fpr_mean": float(np.mean(fprs)), "fpr_std": float(np.std(fprs))}
    return out


def e5_reg_factor(base, factors=(1.0, 100.0, 1000.0), m=100, s=0.75, alpha=0.1, R=200):
    """E5 extra: retrain the model with a different VBLL regularization
    factor (how strongly the last layer is pulled toward its prior;
    KL weight x n).  `base` is the default model (factor 100), reused
    instead of retrained."""
    out = {}
    for f in factors:
        st = base if f == 100.0 else build_setup(base.seed, reg_factor=f)
        r = _e5_rates(st, make_monitor(st), _e5_batches(st, m, s, R), m, alpha)
        r["id_acc"] = st.id_acc
        out[f] = r
    return out


# --------------------------------------------------------------------- E6
def e6_timing(setup, panel_fn=None):
    """E6: how long each step of one live-demo interaction takes."""
    out = {"train_secs": setup.train_secs, "calibrate_secs": {}}
    mon = make_monitor(setup)
    for m in M_GRID:
        t0 = time.perf_counter()
        mon.calibrate(setup.X_val, m)
        out["calibrate_secs"][m] = time.perf_counter() - t0
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    X, y = data.sample_query(500, "harmful_boundary", 0.5, rng)
    phi, thr, alarm = mon.test(X, 0.1)
    baselines.ks_features(setup.X_val, X, 0.1)
    baselines.bbsd(setup.P_val, setup.model.predict_proba(X), 0.1)
    population_accuracy(setup, "harmful_boundary", 0.5)
    out["interaction_compute_secs_m500"] = time.perf_counter() - t0
    if panel_fn is not None:
        import matplotlib.pyplot as plt
        t0 = time.perf_counter()
        fig = panel_fn(setup, mon, "harmful_boundary", 0.5, 500, 0.1, seed=0)
        fig.savefig(io.BytesIO(), format="png", dpi=100)
        plt.close(fig)
        out["interaction_with_plot_secs_m500"] = time.perf_counter() - t0
    lit = make_monitor(setup, engine="literal", T=50)
    t0 = time.perf_counter()
    lit.calibrate(setup.X_val, 100)
    out["literal_calibrate_T50_m100_secs"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    lit.score(X)
    out["literal_score_m500_secs"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------------------- E7
# The two 60-day stories: (shift, day it starts) for the first and second change.
TIMELINES = {
    "A: easier cases, then borderline cases": (("harmless_easier", 20), ("harmful_boundary", 40)),
    "B: within-support drift, then extrapolation": (("harmless_support", 20), ("harmful_extrapolation", 40)),
}


def timeline_schedule(name, days=60):
    """The shift (kind, s) for each of the 60 days: no change until the first
    shift starts, then each shift grows from s = 1/20 to s = 1 over 20 days."""
    (k1, d1), (k2, d2) = TIMELINES[name]
    sched = []
    for d in range(days):
        if d < d1:
            sched.append(("none", 0.0))
        elif d < d2:
            sched.append((k1, (d - d1 + 1) / (d2 - d1)))
        else:
            sched.append((k2, min(1.0, (d - d2 + 1) / 20)))
    return sched


def e7_timeline(setup, mon, name, m=100, alpha=0.1):
    """E7: one batch of m dots per day for 60 days.
    Returns, per day, the true accuracy and which detectors alarmed.  And per
    detector: false alarms (alarms on days when the model was fine) and delay
    (days from when the model got worse until the first alarm)."""
    if m not in mon.Phi:
        mon.calibrate(setup.X_val, m)
    rng = np.random.default_rng(setup.seed + 7)
    days = []
    for kind, s in timeline_schedule(name):
        X, y = data.sample_query(m, kind, s, rng)
        P = setup.model.predict_proba(X)
        days.append({
            "kind": kind, "s": s, "acc": population_accuracy(setup, kind, s),
            "d3m": mon.test(X, alpha)[2],
            "ks": baselines.ks_features(setup.X_val, X, alpha)[1],
            "bbsd": baselines.bbsd(setup.P_val, P, alpha)[1],
            "oracle": baselines.oracle(y, P.argmax(1), setup.id_acc, HARM_DROP)[1],
        })
    harmful = [d["acc"] < setup.id_acc - HARM_DROP for d in days]
    onset = harmful.index(True) if any(harmful) else None
    summary = {}
    for det in ("d3m", "ks", "bbsd", "oracle"):
        false_alarms = sum(d[det] and not h for d, h in zip(days, harmful))
        hits = [i for i, (d, h) in enumerate(zip(days, harmful)) if d[det] and h]
        summary[det] = {"false_alarms": false_alarms,
                        "n_ok_days": int(sum(not h for h in harmful)),
                        "delay": (hits[0] - onset) if (hits and onset is not None) else None,
                        "hit_rate_after_onset": float(np.mean([d[det] for d, h in zip(days, harmful) if h])) if onset is not None else None}
    return {"days": days, "onset": onset, "summary": summary}


# --------------------------------------------------------------------- live Panel B
def batch_size_sweep(setup, mon, kinds, s, alpha=0.1, R=100, m_grid=M_GRID, seed=0):
    """Notebook Panel B: alarm rates vs batch size m for a few shifts.
    Same output format as E4 (plus '_id_acc'), so the same plot function works."""
    rng = np.random.default_rng(seed)
    out = {"_id_acc": setup.id_acc}
    for m in m_grid:
        if m not in mon.Phi:
            mon.calibrate(setup.X_val, m)
        for kind in kinds:
            s_k = 0.0 if kind == "none" else s
            Xs, ys = draw_batches(kind, s_k, m, R, rng)
            r = detect(setup, mon, Xs, ys, alpha)
            r["acc"] = population_accuracy(setup, kind, s_k)
            out[f"{kind}|{m}"] = r
    return out


def load_or_build_setup(seed, ckpt_path=None):
    """Notebook start-up: load the model saved by run_spike.py if it exists
    (instant), otherwise train it (15-60 s on a laptop)."""
    import os
    from .model_vbll import VBLLNet
    if ckpt_path is None or not os.path.exists(ckpt_path):
        return build_setup(seed)
    X_tr, _, X_val, _ = data.make_splits(seed)
    model = VBLLNet(n_train=len(X_tr))
    model.load_state_dict(torch.load(ckpt_path))
    model.eval()
    X_id = data.sample_id(POP_N, np.random.default_rng(seed + 10_000))
    return Setup(seed, model, 0.0, X_val, model.predict_proba(X_val),
                 data.expected_accuracy(X_id, model.predict(X_id)))
