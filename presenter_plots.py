"""Simpler figures for the talk: the presenter page (app.py) and one slide figure.

Drawing only.  Every number shown comes from the same code as the notebook
(src/plots.panel_a and src/experiments); this file just draws it with fewer
labels and larger text, and labels only the 3 shifts used in the talk.

Regenerate the slide figure (results/figures/e1_disagreement_map.png):

    python presenter_plots.py
"""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from src import data, plots   # noqa: E402

INK, INK2, MUTED = plots.INK, plots.INK2, plots.MUTED
ORANGE = plots.QUERY          # the new batch and this batch's score
BLUE_LIGHT = "#86b6ef"        # histogram of normal scores

# The 3 shifts of the talk, and where each one moves the data (at s = 1).
TALK_SHIFTS = {
    "harmful_boundary": ("harmful:\nborderline", (0.0, -1.3)),
    "harmless_easier": ("harmless:\neasier", (0.0, 3.4)),
    "harmful_extrapolation": ("harmful:\nbend", (4.6, -1.6)),
}

BIG = {"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
       "xtick.labelsize": 11, "ytick.labelsize": 11}


def _label_shifts(ax, fontsize, box_fc):
    for label, (cx, cy) in TALK_SHIFTS.values():
        ax.annotate(label, (cx, cy), fontsize=fontsize, color=INK, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.25", fc=box_fc, ec="none", alpha=0.85))


def live_figure(setup, mon, info, kind, s, m, batch_seed, tau, p_grid, bg):
    """The presenter page's figure.

    Left: where D3M sees disagreement (shading), the true line, the model's
    line, and the new batch (orange; x = model wrong).
    Right: D3M's score for this batch (orange) against the scores of
    normal batches (histogram) and the threshold (dashed).
    `info` is fig.info from src/plots.panel_a, so the numbers are the notebook's.
    """
    # the same batch panel_a tested: it is the first draw from default_rng(batch_seed)
    X, _ = data.sample_query(m, kind, s, np.random.default_rng(batch_seed))
    wrong = setup.model.predict_proba(X).argmax(1) != (data.true_prob(X) > 0.5)
    phi, thr = info["phi"], info["threshold"]
    Phi = mon.Phi[m]

    with plt.rc_context(BIG):
        # wide and flat, so the figure stays short on wide screens (no scrolling)
        fig = plt.figure(figsize=(15, 4.6), facecolor=bg)
        a1, a2 = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.6, 1]))
        for a in (a1, a2):
            a.set_facecolor(bg)

        # ---- left: the data
        plots.disagreement_map(a1, setup.model, tau, p_grid=p_grid)
        tr = setup.X_val[:300]
        a1.scatter(tr[:, 0], tr[:, 1], s=4, color=MUTED, alpha=0.5, lw=0)
        a1.scatter(X[~wrong, 0], X[~wrong, 1], s=22, color=ORANGE, edgecolor=bg, lw=0.6)
        a1.scatter(X[wrong, 0], X[wrong, 1], s=36, color=ORANGE, marker="x", lw=1.6)
        _label_shifts(a1, 11, bg)
        a1.text(4.35, 4.3, "true line", fontsize=11, color=INK, va="center")
        a1.text(-5.7, 0.55, "model's line", fontsize=11, color=INK, va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc=bg, ec="none", alpha=0.85))
        a1.set_xlabel(""); a1.set_ylabel("")
        a1.set_title("New batch  (orange, × = model wrong)", loc="left")

        # ---- right: D3M's score against normal batches
        bins = np.arange(min(Phi.min(), phi) - 0.5 / m, max(Phi.max(), phi) + 1.5 / m, 1.0 / m)
        a2.hist(Phi, bins=bins, color=BLUE_LIGHT, edgecolor=bg, lw=0.8)
        a2.axvline(thr, color=INK, ls="--", lw=1.6)
        a2.axvline(phi, color=ORANGE, lw=3)
        top = a2.get_ylim()[1]
        a2.text(thr, top * 1.02, f"threshold {thr:.2f}", ha="center", va="bottom", fontsize=11, color=INK)
        # label on the side of the orange line with room (never over the y-axis label)
        x0, x1 = a2.get_xlim()
        on_right = phi >= thr or (phi - x0) < 0.3 * (x1 - x0)
        side = "left" if on_right else "right"
        nudge = 0.6 / m if on_right else -0.6 / m
        a2.text(phi + nudge, top * 0.85, f"this batch\n{phi:.2f}", ha=side, va="top",
                fontsize=12, color=ORANGE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc=bg, ec="none", alpha=0.9))
        a2.set_yticks([]); a2.grid(False)
        a2.set_ylabel("number of normal batches", fontsize=11)
        a2.set_xlabel("D3M score φ (share of the batch that disagrees)")
        a2.set_title("D3M: this batch vs normal", loc="left", pad=22)
        fig.tight_layout()
    return fig


def slide_map(setup, temperature=1.0):
    """The setup slide: where D3M sees disagreement, with the 3 talk shifts labelled.
    Same as src/plots.fig_e1 (same model, same exact-engine shading), but with
    only the 3 shifts used in the talk instead of all five."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    im = plots.disagreement_map(ax, setup.model, temperature)
    tr = setup.X_val[:400]
    ax.scatter(tr[:, 0], tr[:, 1], s=4, color=MUTED, alpha=0.7, lw=0)
    _label_shifts(ax, 8, plots.SURFACE)
    plots._boundary_legend(ax)
    ax.legend(loc="lower right", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("p(x) = P(one D3M draw disagrees with model)", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(f"Where D3M sees disagreement (seed {setup.seed}, tau = {temperature:g}); "
                 "labels mark where each shift (s = 1) moves the data")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    matplotlib.use("Agg")
    from src import experiments as E
    st = E.load_or_build_setup(0, os.path.join(HERE, "results", "checkpoints", "model_seed0.pt"))
    out = os.path.join(HERE, "results", "figures", "e1_disagreement_map.png")
    slide_map(st).savefig(out, dpi=130)       # same size and resolution as run_spike.py
    print("saved", out)
