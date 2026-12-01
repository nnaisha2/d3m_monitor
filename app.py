"""Presenter web page: harmful vs harmless shifts, live.

A small local web app for the talk.  It shows ONE thing from demo.ipynb: the
main view (one batch of new data, tested by D3M, KS and BBSD).  It uses the
same model, the same stored Phi and the same figure as the notebook, so both
always agree.

Start it from the project folder, with the project's environment active:

    python -m streamlit run app.py

Your browser opens at http://localhost:8501.  Stop it with Ctrl + C.

The page has:
  * a row of buttons, one per demo step (each sets every control at once),
  * the controls in the left sidebar,
  * four big cards: the truth (did the model get worse?) and each detector's
    verdict, marked as a right or wrong call,
  * the figure from the notebook,
  * a button to repeat the test on many batches (alarm rate),
  * below: every parameter explained, and a table of useful combinations.
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")                      # draw pictures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from src import experiments as E, live, plots   # noqa: E402
from src.experiments import HARM_DROP            # noqa: E402

PAGE_BG = "#fff5eb"   # same as backgroundColor in .streamlit/config.toml
# Draw the figures on the page colour too (only in this app; the notebook keeps its own).
plt.rcParams.update({"figure.facecolor": PAGE_BG, "axes.facecolor": PAGE_BG,
                     "savefig.facecolor": PAGE_BG})

CKPT = os.path.join(HERE, "results", "checkpoints", "model_seed0.pt")
NUMBERS = os.path.join(HERE, "results", "presenter_rates.json")

# ------------------------------------------------------------------ settings
# Every control, with its default (the same defaults as the notebook).
BASE = dict(live.BASE)
KIND_NAMES = [k for _, k in live.SHIFT_OPTIONS]
KIND_LABEL = {k: label for label, k in live.SHIFT_OPTIONS}
RULE_LABEL = {k: label for label, k in live.RULES}
K_OPTIONS = [10, 100, 1000, 5000]
TAU_OPTIONS = [0.5, 1.0, 2.0, 5.0, 10.0]

# Useful combinations.  The first six are the presenter sequence (buttons at
# the top); the rest are extra experiments for the table at the bottom.
# Each one: name, the controls it changes, what to expect, and the lesson.
COMBOS = [
    dict(name="0. no change", set=dict(kind="none", s=0.0),
         expect="Accuracy stays 0.85. Nobody should alarm.",
         lesson="The starting point. Over many batches each detector still alarms about "
                "1 time in 10, because we accept α = 0.1 false alarms."),
    dict(name="1. borderline", set=dict(kind="harmful_boundary", s=0.5),
         expect="Accuracy 0.77 (−8 points, harmful). KS, BBSD and D3M all alarm.",
         lesson="Harm that comes from more unsure cases: D3M catches it (99% of batches)."),
    dict(name="2. easier", set=dict(kind="harmless_easier", s=0.5),
         expect="Accuracy 1.00 (+15 points). KS and BBSD alarm, D3M stays quiet.",
         lesson="The paper's point: the data changed, but for the better. "
                "Only D3M knows not to alarm."),
    dict(name="3. bend", set=dict(kind="harmful_extrapolation", s=0.75),
         expect="Accuracy 0.71 (−14 points, harmful). KS alarms, D3M stays quiet.",
         lesson="The weak point (my own stress test): the model is confidently wrong, so "
                "D3M sees nothing (about 1 batch in 10, like no change at all)."),
    dict(name="4. lucky bend", set=dict(kind="harmless_luck", s=0.75),
         expect="Accuracy 0.85 (no change, harmless). KS alarms, D3M stays quiet.",
         lesson="The mirror image of the bend. D3M alarms on it about as often (1 in 5) "
                "as on the harmful bend: it cannot tell the two apart."),
    dict(name="5. τ = 10", set=dict(kind="harmful_boundary", s=0.5, tau=10.0),
         expect="Same harmful batch as step 1, but D3M now stays quiet.",
         lesson="Temperature τ = 10 makes every point look unsure, so the borderline "
                "points no longer stand out. Detection falls from 99% to about 1 in 3."),
    # ---- extra combinations (table only)
    dict(name="bend, batch seed 1", set=dict(kind="harmful_extrapolation", s=0.75, batch_seed=1),
         expect="This time D3M alarms (φ̃ = 0.48).",
         lesson="One of the rare bend alarms: it depends on which dots happened to be drawn."),
    dict(name="borderline, only 10 dots", set=dict(kind="harmful_boundary", s=0.75, m=10),
         expect="Accuracy 0.70. D3M alarms, but only just: φ̃ = 0.90 lands exactly on the "
                "threshold (a tie). KS stays quiet.",
         lesson="D3M needs little data: 84% detection at m = 10, against KS 18% and BBSD 35%."),
    dict(name="ties: no change, m = 25", set=dict(kind="none", s=0.0, m=25),
         expect="Usually quiet. Switch the tie rule and compare the many-batch rate.",
         lesson="φ can only be 0/25, 1/25, ..., so many values land exactly on the threshold. "
                "The official ≥ rule counts them all: 0.21 false alarms instead of 0.10. "
                "The random tie-break gives 0.14."),
    dict(name="easier, only a little", set=dict(kind="harmless_easier", s=0.25),
         expect="Accuracy 0.97. KS and BBSD already alarm.",
         lesson="Even a small harmless change sets off KS and BBSD every time (1.00)."),
    dict(name="inside the training region", set=dict(kind="harmless_support", s=1.0),
         expect="Accuracy unchanged (0.85). KS alarms; D3M and BBSD stay quiet.",
         lesson="A harmless change that stays where the model was trained: the dots move into "
                "the left half of the cloud. KS still sees that they moved."),
    dict(name="few draws: K = 10", set=dict(kind="harmful_boundary", s=0.75, K=10),
         expect="Still alarms; the threshold drops from 0.44 to 0.35.",
         lesson="K changes φ and the threshold together, so the decision barely changes."),
]
PRESENTER = COMBOS[:6]


# ------------------------------------------------------------------ the model (loaded once)
@st.cache_resource(show_spinner="Loading the trained model and the stored Φ ...")
def get_demo():
    """Load the saved seed-0 model and the stored Phi, once per server start."""
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    setup = E.load_or_build_setup(0, CKPT)
    return live.LiveDemo(setup)


@st.cache_data
def stored_rates():
    """The rates over 200 batches from results/presenter_rates.json."""
    if not os.path.exists(NUMBERS):
        return []
    d = json.load(open(NUMBERS, encoding="utf-8"))
    return [r for v in d.values() if isinstance(v, list) for r in v]


def find_stored(c):
    """Stored 200-batch rates for exactly these settings, if they exist."""
    for r in stored_rates():
        if (r["kind"] == c["kind"] and abs(r["s"] - c["s"]) < 1e-9 and r["m"] == c["m"]
                and r["K"] == c["K"] and abs(r["tau"] - c["tau"]) < 1e-9
                and abs(c["alpha"] - 0.1) < 1e-9):
            return r
    return None


def run_once(demo, c):
    """One batch: the same steps as LiveDemo.run in the notebook, but the
    figure is returned instead of shown.  Returns (figure, info) or (None, message)."""
    mon, msg = demo.monitor(c["K"], c["tau"], c["m"], c["exact"])
    if mon is None:
        return None, msg
    mon.gen.manual_seed(1_000_000 + c["batch_seed"])    # same settings -> same picture
    mon.rng = np.random.default_rng(1_000_000 + c["batch_seed"])
    fig = plots.panel_a(demo.st, mon, c["kind"], c["s"], c["m"], c["alpha"], seed=c["batch_seed"],
                        rule=c["rule"], p_grid=demo.p_grid(float(c["tau"])),
                        title=f"{live.SHORT[c['kind']]}, strength s = {c['s']:g}, batch seed {c['batch_seed']}")
    return fig, fig.info


def many_batches(demo, c, R):
    """Repeat the test on R new batches; return each detector's alarm rate."""
    mon, msg = demo.monitor(c["K"], c["tau"], c["m"], c["exact"])
    if mon is None:
        return None
    mon.gen.manual_seed(0)
    mon.rng = np.random.default_rng(0)
    Xs, ys = E.draw_batches(c["kind"], c["s"], c["m"], R, np.random.default_rng(12345))
    return E.detect(demo.st, mon, Xs, ys, c["alpha"])


# ------------------------------------------------------------------ controls
def apply_combo(combo):
    """Button callback: set every control (defaults + this combination)."""
    for k, v in {**BASE, **combo["set"]}.items():
        st.session_state[k] = v
    st.session_state["combo"] = combo["name"]
    st.session_state.pop("many", None)


def init_state():
    if "kind" not in st.session_state:
        apply_combo(PRESENTER[1])          # start on step 1, like the notebook


def sidebar_controls():
    sb = st.sidebar
    sb.header("Controls")
    sb.selectbox("shift", KIND_NAMES, key="kind", format_func=lambda k: KIND_LABEL[k],
                 help="How the new data differs from the training data. Only the dots move; "
                      "the true line never changes.")
    sb.slider("strength s", 0.0, 1.0, step=0.05, key="s",
              help="0 = no change, 1 = full change.")
    sb.select_slider("batch size m", options=list(E.M_GRID), key="m",
                     help="How many new, unlabelled dots the monitors see at once.")
    sb.slider("level α", 0.01, 0.30, step=0.01, key="alpha",
              help="The false-alarm rate we accept. The threshold is the (1 − α)-quantile of Φ.")
    sb.radio("tie rule", [k for _, k in live.RULES], key="rule", format_func=lambda k: RULE_LABEL[k],
             help="Official ≥: the paper's rule. Random tie-break: our fix for values that "
                  "land exactly on the threshold.")
    with sb.expander("Advanced: K, τ, batch seed, engine"):
        st.selectbox("K draws", K_OPTIONS, key="K",
                     help="How many random versions of the model D3M draws.")
        st.selectbox("temperature τ", TAU_OPTIONS, key="tau",
                     help="Scores are divided by τ before the softmax. Bigger τ = every dot looks more unsure.")
        st.slider("batch seed", 0, 50, key="batch_seed",
                  help="Which random batch of dots is drawn. Same seed = same batch.")
        st.checkbox("fast equivalent (exact engine)", key="exact",
                    help="Computes the same φ with maths instead of rolling the dice. "
                         "Needed for K/τ combinations that are not stored.")
        st.caption("Stored for the literal engine: K = 10 or 5000, τ = 1 or 10, every m. "
                   "For anything else, tick the exact engine.")
    return {k: st.session_state[k] for k in BASE}


# ------------------------------------------------------------------ verdict cards
CARD_CSS = """
<style>
.cards {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 4px 0 10px;}
.card {border-radius: 10px; padding: 12px 14px; border: 1px solid #e8d3bd; background: #fffaf5;}
.card .who {font-size: 0.85rem; color: #52514e; margin-bottom: 2px;}
.card .what {font-size: 1.55rem; font-weight: 700; line-height: 1.2;}
.card .why {font-size: 0.85rem; color: #52514e; margin-top: 4px;}
.alarm {background: #fdecec; border-color: #e34948;} .alarm .what {color: #c62f2e;}
.quiet .what {color: #52514e;}
.harm {background: #fdecec; border-color: #e34948;} .harm .what {color: #c62f2e;}
.fine {background: #eef7f1; border-color: #1baf7a;} .fine .what {color: #13805a;}
.right {color: #13805a; font-weight: 600;} .wrong {color: #c62f2e; font-weight: 600;}
</style>
"""


def cards_html(info, c):
    harmful = info["acc"] < info["id_acc"] - HARM_DROP
    pts = 100 * (info["acc"] - info["id_acc"])
    truth = (f'<div class="card {"harm" if harmful else "fine"}"><div class="who">The truth (uses labels)</div>'
             f'<div class="what">{"HARMFUL" if harmful else "not harmful"}</div>'
             f'<div class="why">accuracy {info["acc"]:.2f} ({pts:+.0f} points vs {info["id_acc"]:.2f})</div></div>')

    def card(name, alarm, detail):
        right = alarm == harmful
        call = '<span class="right">✔ right call</span>' if right else '<span class="wrong">✘ wrong call</span>'
        return (f'<div class="card {"alarm" if alarm else "quiet"}"><div class="who">{name}</div>'
                f'<div class="what">{"ALARM" if alarm else "quiet"}</div>'
                f'<div class="why">{call} · {detail}</div></div>')

    if c["rule"] == "official":
        d3m_detail = f'φ̃ = {info["phi"]:.2f} {"≥" if info["phi"] >= info["threshold"] else "<"} threshold {info["threshold"]:.2f}'
    else:
        d3m_detail = f'p = {info["p_value_tiefix"]:.2f} {"≤" if info["d3m"] else ">"} α = {c["alpha"]:g}'
    return (CARD_CSS + '<div class="cards">' + truth
            + card("D3M", info["d3m"], d3m_detail)
            + card("KS (inputs)", info["ks"], "did the dots move?")
            + card("BBSD (model outputs)", info["bbsd"], "did the answers change?")
            + "</div>")


def rates_table(r):
    row = lambda name, v: f"| {name} | {v:.2f} |"
    return "\n".join(["| detector | alarm rate |", "|---|---|",
                      row("D3M (official ≥)", r["d3m"]), row("D3M (random tie-break)", r["d3m_tiefix"]),
                      row("KS", r["ks"]), row("BBSD", r["bbsd"])])


# ------------------------------------------------------------------ page
st.set_page_config(page_title="D3M live: harmful vs harmless", layout="wide")
init_state()
demo = get_demo()

st.title("Does the monitor alarm only when the model gets worse?")
st.caption("D3M (label-free monitor) against two classic drift detectors, KS and BBSD. "
           "Model seed 0, literal engine, stored Φ: the same as demo.ipynb.")

st.markdown("**Presenter sequence:** one click sets every control.")
cols = st.columns(len(PRESENTER))
for col, combo in zip(cols, PRESENTER):
    col.button(combo["name"], on_click=apply_combo, args=(combo,), width="stretch")

c = sidebar_controls()

# what changed since the last button click?
active = next((x for x in COMBOS if x["name"] == st.session_state.get("combo")), None)
if active and any(c[k] != v for k, v in {**BASE, **active["set"]}.items()):
    active = None                                   # a control was moved by hand

t0 = time.perf_counter()
with st.spinner("Testing this batch ..."):
    fig, info = run_once(demo, c)
if fig is None:
    st.warning(info)
    st.stop()

if active:
    st.info(f"**{active['name']}** — expected: {active['expect']}  \n**Lesson:** {active['lesson']}")
st.markdown(cards_html(info, c), unsafe_allow_html=True)
st.pyplot(fig, width="stretch")
plt.close(fig)
st.caption(f"Left: the dots (orange; × = model wrong) on the map of where D3M sees disagreement "
           f"(dark = unsure). Right: Φ, what φ looks like on normal data; dashed = threshold, "
           f"orange = this batch's φ̃. Orange at or right of dashed = D3M alarm.  "
           f"(updated in {time.perf_counter() - t0:.1f} s)")

# ---- many batches
st.subheader("One batch can be lucky. What happens over many batches?")
known = find_stored(c)
left, right = st.columns(2)
with left:
    if known:
        st.markdown("**Stored result, 200 batches** (results/presenter_rates.json):")
        st.markdown(rates_table(known))
    else:
        st.markdown("No stored 200-batch result for exactly these settings. Use the button.")
with right:
    R = st.radio("batches", [50, 200], horizontal=True,
                 help="50 takes a few seconds; 200 takes about 10-20 seconds.")
    if st.button(f"Run {R} new batches now"):
        with st.spinner(f"Testing {R} batches ..."):
            st.session_state["many"] = (R, many_batches(demo, c, R), dict(c))
    many = st.session_state.get("many")
    if many and many[1] is not None and many[2] == c:    # only if the settings still match
        n, r, _ = many
        st.markdown(f"**Live result, {n} batches:**")
        st.markdown(rates_table(r))
st.caption("Alarm rate = the share of batches on which a detector alarmed. On a harmful shift, "
           "higher is better. On a harmless shift or no change, it should be about α.")

# ---- explanations
st.divider()
st.header("Every parameter, explained")
st.markdown("""
| parameter | what it is | values | what happens when you change it |
|---|---|---|---|
| **shift** | how the new data differs from the training data. Only the dots move; the true line never changes | no change; 2 harmful; 3 harmless | decides whether the model really gets worse. "Harmful" is *measured*: accuracy drops more than 5 points |
| **strength s** | how far the change goes | 0 (none) to 1 (full) | bigger s = stronger effect on accuracy, and an easier change for every detector to spot |
| **batch size m** | how many new, unlabelled dots the monitors see at once | 10, 25, 50, 100, 250, 500 | more dots = more evidence, so fewer lucky misses. Small m is where D3M shines |
| **level α** | the false-alarm rate we accept | 0.01 to 0.30 (default 0.1) | bigger α = lower threshold = more alarms, both right and wrong |
| **tie rule** | what to do when φ̃ lands *exactly* on the threshold | official ≥ / random tie-break | official counts every tie as an alarm (too many false alarms at small m); the tie-break fixes that |
| **K draws** | how many random versions of the model D3M draws | 10, 100, 1000, 5000 (paper: 5000) | more draws = higher φ *and* higher threshold, so the decision barely changes |
| **temperature τ** | scores are divided by τ before turning into probabilities | 0.5 to 10 (paper: 1) | big τ makes every dot look unsure, so harmful batches stop standing out |
| **batch seed** | which random batch is drawn | 0 to 50 | same seed = same picture. Change it to see how much one batch can vary |
| **exact engine** | the same φ computed with maths instead of rolling dice | off / on | same answer, faster; needed for K/τ combinations without a stored Φ |
""")

st.header("Useful combinations")
st.markdown("Click **load** to set every control. Not listed = the default "
            "(m = 100, α = 0.1, official rule, K = 5000, τ = 1, batch seed 0).")
head = st.columns([1.3, 2.2, 3, 4.2, 0.8])
for h, t in zip(head, ["name", "settings", "what you should see", "lesson", ""]):
    h.markdown(f"**{t}**")
for combo in COMBOS:
    row = st.columns([1.3, 2.2, 3, 4.2, 0.8])
    row[0].markdown(combo["name"])
    row[1].markdown(", ".join(f"{k} = {live.SHORT.get(v, v) if k == 'kind' else v}"
                              for k, v in combo["set"].items()))
    row[2].markdown(combo["expect"])
    row[3].markdown(combo["lesson"])
    row[4].button("load", key=f"load_{combo['name']}", on_click=apply_combo, args=(combo,))
