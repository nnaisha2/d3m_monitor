"""Everything the live notebook needs, so that each notebook cell stays short.

The live view uses the LITERAL engine (the paper's algorithm step by step):
  * Phi (the ID reference set) is loaded from results/phi_literal/, computed
    beforehand by precompute_phi.py, because a literal calibration takes
    4 s (m = 10) to 3.5 min (m = 500).
  * The query score phi~ is computed live, literally: K logit draws per input,
    temperature softmax, sampled labels, DisRate(k), max over k.
  * The background map p(x) is a literal Monte Carlo estimate too
    (draw logits, sample labels, count disagreements).
If a (K, tau, m) combination is not precomputed, the notebook says so and does
NOT silently switch engines.  The exact engine is available as an explicitly
labelled "fast equivalent" (a checkbox, off by default).
"""
import time

import numpy as np
import torch

from . import experiments as E, phi_store, plots
from .d3m import D3M, point_disagreement_literal
from .experiments import HARM_DROP

SHIFT_OPTIONS = [   # (plain-language label, internal name)
    ("No change: same data as in training", "none"),
    ("Harmful: more borderline cases", "harmful_boundary"),
    ("Harmful: data moves into the bend (model confidently wrong)", "harmful_extrapolation"),
    ("Harmless: easier, clear-cut cases", "harmless_easier"),
    ("Harmless: data stays inside the training region", "harmless_support"),
    ("Harmless by luck: data moves left, model happens to be right", "harmless_luck"),
]
SHORT = {"none": "no change", "harmful_boundary": "harmful: more borderline cases",
         "harmful_extrapolation": "harmful: into the bend", "harmless_easier": "harmless: easier cases",
         "harmless_support": "harmless: inside training region",
         "harmless_luck": "harmless by luck: moves left"}
RULES = [("official (≥)", "official"), ("random tie-break (fix)", "tiebreak")]
MAP_DRAWS = 1000      # label draws per grid point for the background map

# Presenter sequence (FEASIBILITY_REPORT.md, sec. 5).  Every preset sets ALL controls.
BASE = dict(kind="harmful_boundary", s=0.5, m=100, alpha=0.1, rule="official",
            K=5000, tau=1.0, batch_seed=0, exact=False)
PRESETS = [
    ("1. borderline", dict(kind="harmful_boundary", s=0.5)),
    ("2. easier", dict(kind="harmless_easier", s=0.5)),
    ("3. bend", dict(kind="harmful_extrapolation", s=0.75)),
    ("4. lucky bend", dict(kind="harmless_luck", s=0.75)),
    ("5. tau = 10", dict(kind="harmful_boundary", s=0.5, tau=10.0)),
]


class LiveDemo:
    def __init__(self, setup):
        self.st = setup
        self._mons, self._maps = {}, {}
        self.fingerprint = phi_store.fingerprint(setup)
        d = phi_store.load(5000, 1.0)
        self.model_ok = d is not None and phi_store.same_model(d["model"], self.fingerprint)

    # ------------------------------------------------------------ monitors
    def monitor(self, K, tau, m, exact=False):
        """(D3M monitor with Phi[m] ready, None) or (None, explanation)."""
        key = (K, float(tau), exact)
        if key not in self._mons:
            self._mons[key] = D3M(self.st.model.logit_dist, K=K, temperature=tau, T=1000,
                                  seed=self.st.seed, engine="exact" if exact else "literal")
        mon = self._mons[key]
        if m in mon.Phi:
            return mon, None
        if exact:                                   # exact engine: calibrate now (< 4 s)
            mon.calibrate(self.st.X_val, m)
            return mon, None
        d = phi_store.load(K, tau)
        if d is not None and not phi_store.same_model(d["model"], self.fingerprint):
            return None, ("The stored literal Phi was computed with a different trained model. "
                          "Re-run `python precompute_phi.py --force`.")
        Phi = phi_store.phi_array(d, m)
        if Phi is None:
            have = phi_store.available(K, tau)
            est = 0.45e-3 * m * K / 5000 * 1000
            return None, (f"Not precomputed: literal engine with K = {K}, tau = {tau:g}, m = {m}"
                          f"{f' (stored for this K, tau: m = {have})' if have else ''}. "
                          f"Either run `python precompute_phi.py --K {K} --tau {tau:g} --m {m}` "
                          f"(about {max(est, 1):.0f} s), or tick 'fast equivalent (exact engine)'.")
        mon.Phi[m] = Phi
        return mon, None

    def p_grid(self, tau):
        """Literal Monte Carlo estimate of p(x) on the plotting grid (cached per tau)."""
        if tau not in self._maps:
            _, _, P = plots._grid()
            mu, var = self.st.model.logit_dist(P)
            g = torch.Generator().manual_seed(2024)
            self._maps[tau] = point_disagreement_literal(mu, var, MAP_DRAWS, tau, g)
        return self._maps[tau]

    # ------------------------------------------------------------ one interaction
    def run(self, kind="harmful_boundary", s=0.5, m=100, alpha=0.1, rule="official",
            K=5000, tau=1.0, batch_seed=1, exact=False, show=True):
        """Draw a query batch, test it with D3M / KS / BBSD, plot, return info."""
        import matplotlib.pyplot as plt
        t0 = time.perf_counter()
        mon, msg = self.monitor(K, tau, m, exact)
        if mon is None:
            print(msg)
            return None
        mon.gen.manual_seed(1_000_000 + batch_seed)    # same settings -> same posterior draws -> same picture
        mon.rng = np.random.default_rng(1_000_000 + batch_seed)
        fig = plots.panel_a(self.st, mon, kind, s, m, alpha, seed=batch_seed, rule=rule,
                            p_grid=self.p_grid(float(tau)),
                            title=f"{SHORT[kind]}, strength s = {s:g}, batch seed {batch_seed}")
        info = fig.info
        info["secs"] = time.perf_counter() - t0
        if show:
            plt.show()
            print(status_line(info))
            print(f"(D3M {'exact engine - fast equivalent' if exact else 'literal engine'}; "
                  f"phi~ computed in {info['score_secs']:.2f} s; whole update {info['secs']:.1f} s)")
        else:
            plt.close(fig)
        return info


def status_line(i):
    """One plain-language line, e.g.
    True accuracy 0.71 (-14 points). KS: ALARM. BBSD: no alarm. D3M: no alarm (phi~ = 0.46 < threshold 0.47)."""
    verdict = lambda b: "ALARM" if b else "no alarm"
    pts = 100 * (i["acc"] - i["id_acc"])
    harm = ", harmful" if i["acc"] < i["id_acc"] - HARM_DROP else ""
    if i["rule"] == "official":
        cmp_ = "≥" if i["phi"] >= i["threshold"] else "<"
        tie = ", a tie: equal values count as alarm" if i["phi"] == i["threshold"] else ""
        d3m = f"D3M: {verdict(i['d3m'])} (φ̃ = {i['phi']:.3f} {cmp_} threshold {i['threshold']:.3f}{tie})"
    else:
        cmp_ = "≤" if i["d3m"] else ">"
        d3m = (f"D3M with random tie-break: {verdict(i['d3m'])} (p = {i['p_value_tiefix']:.2f} {cmp_} "
               f"α = {i['alpha']:g}; φ̃ = {i['phi']:.3f}, threshold {i['threshold']:.3f})")
    pts_txt = f"{pts:+.0f}".replace("-", "−")          # typographic minus sign
    return (f"True accuracy {i['acc']:.2f} ({pts_txt} points{harm}). "
            f"KS: {verdict(i['ks'])}. BBSD: {verdict(i['bbsd'])}. {d3m}.")


# ------------------------------------------------------------ widgets (notebook UI)
def build_ui(demo):
    """Main view (shift, s, m, alpha, tie rule) + a collapsed Advanced section
    (K, tau, batch seed, exact engine) + one output area.
    Returns (panel, presenter_buttons, apply_preset)."""
    import ipywidgets as w
    wide = {"description_width": "90px"}
    c = dict(
        kind=w.Dropdown(options=SHIFT_OPTIONS, value=BASE["kind"], description="shift",
                        style=wide, layout=w.Layout(width="560px")),
        s=w.FloatSlider(value=BASE["s"], min=0, max=1, step=0.05, description="strength s", style=wide),
        m=w.SelectionSlider(options=list(E.M_GRID), value=BASE["m"], description="batch size m", style=wide),
        alpha=w.FloatSlider(value=BASE["alpha"], min=0.01, max=0.3, step=0.01, description="level α", style=wide),
        rule=w.ToggleButtons(options=RULES, value=BASE["rule"], description="tie rule", style=wide),
        K=w.Dropdown(options=[10, 100, 1000, 5000], value=BASE["K"], description="K draws", style=wide),
        tau=w.Dropdown(options=[0.5, 1.0, 2.0, 5.0, 10.0], value=BASE["tau"], description="temperature τ", style=wide),
        batch_seed=w.IntSlider(value=BASE["batch_seed"], min=0, max=50, description="batch seed", style=wide),
        exact=w.Checkbox(value=BASE["exact"], description="fast equivalent (exact engine)", indent=False),
    )
    out = w.Output()
    hold = {"on": False}

    def render(*_):
        if hold["on"]:
            return
        with out:
            out.clear_output(wait=True)
            demo.run(**{k: v.value for k, v in c.items()})

    for v in c.values():
        v.observe(render, names="value")
    adv = w.Accordion(children=[w.VBox([w.HBox([c["K"], c["tau"]]), w.HBox([c["batch_seed"], c["exact"]])])])
    adv.set_title(0, "Advanced: K, temperature τ, batch seed, exact engine")
    adv.selected_index = None                     # collapsed

    def apply(preset):
        hold["on"] = True                         # set all controls, then draw once
        for k, v in {**BASE, **preset}.items():
            c[k].value = v
        hold["on"] = False
        render()

    buttons = []
    for name, p in PRESETS:
        b = w.Button(description=name, layout=w.Layout(width="120px"))
        b.on_click(lambda _, p=p: apply(p))
        buttons.append(b)
    panel = w.VBox([c["kind"], w.HBox([c["s"], c["m"]]), w.HBox([c["alpha"], c["rule"]]), adv, out])
    render()
    return panel, w.VBox([w.HBox(buttons), out]), apply


# ------------------------------------------------------------ Panels B and C (literal engine)
def literal_monitor_all_m(demo, K=5000, tau=1.0):
    """One literal monitor with the stored Phi for every m."""
    for m in E.M_GRID:
        mon, msg = demo.monitor(K, tau, m)
        if mon is None:
            raise RuntimeError(msg)
    mon.gen.manual_seed(0)                    # same draws every time the panel is run
    mon.rng = np.random.default_rng(0)
    return mon


def panel_b(demo, kind, s, alpha=0.1, R=30):
    """Alarm rate vs batch size m: R query batches per m for 'no change' and `kind`."""
    import matplotlib.pyplot as plt
    t0 = time.perf_counter()
    mon = literal_monitor_all_m(demo)
    res = E.batch_size_sweep(demo.st, mon, ["none", kind], s, alpha, R)
    plots.fig_rates([res], ["none", kind], E.M_GRID, lambda k, m: f"{k}|{m}", "batch size m",
                    f"Panel B: alarm rate vs batch size (s = {s}, alpha = {alpha}, R = {R} batches per point, "
                    f"literal engine, seed 0)", alpha=alpha, logx=True)
    plt.show()
    print(f"computed in {time.perf_counter() - t0:.1f} s")
    return res


def panel_c(demo, name):
    """60-day monitoring timeline, one batch of m = 100 per day."""
    import matplotlib.pyplot as plt
    t0 = time.perf_counter()
    mon = literal_monitor_all_m(demo)
    res = E.e7_timeline(demo.st, mon, name)
    plots.fig_e7({name: res}, demo.st.id_acc)
    plt.show()
    for det, v in res["summary"].items():
        print(f"{det:7s} false alarms {v['false_alarms']:2d}/{v['n_ok_days']} ok days,  "
              f"delay after onset: {v['delay']} days,  alarm rate after onset {v['hit_rate_after_onset']:.2f}")
    print(f"computed in {time.perf_counter() - t0:.1f} s")
    return res
