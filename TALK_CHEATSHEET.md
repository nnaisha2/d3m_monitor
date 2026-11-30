# Talk cheat sheet: D3M demo (7 December)

All numbers come from the **live model** (seed 0) with the **literal engine**, 200 random batches per condition, m = 100, α = 0.1, K = 5000, τ = 1 unless stated otherwise (`results/cheatsheet_numbers.json`). ID accuracy is 0.85.

## D3M in three stages

1. **Train.** Train a classifier whose last layer is Bayesian (VBLL). For every input it gives a *distribution* over class scores, not one score. The deployed model uses the mean.
2. **Calibrate.** Take 1000 random batches of m normal (in-distribution) inputs. For each batch, draw K = 5000 random versions of the scores, sample a label from each, and record the highest share of labels that disagree with the deployed model: **φ**. The 1000 values form the reference histogram **Φ**: "how much disagreement is normal".
3. **Deploy.** For a new unlabelled batch, compute φ̃ the same way. **Alarm if φ̃ ≥ the (1−α)-quantile of Φ.**

In one line: D3M alarms when the model's own posterior is *more unsure* about the new batch than about normal batches.

## The main-view controls

| Control | What it does | What to expect when you change it |
|---|---|---|
| **shift** | the kind of change in the incoming data | Borderline: everything alarms. Easier: only KS/BBSD alarm. Bend: KS alarms, D3M stays quiet although accuracy drops 14 points. |
| **strength s** | 0 = no change, 1 = full change | Harmful shifts: accuracy falls as s grows. D3M follows it for borderline cases, not for the bend. |
| **batch size m** | how many inputs D3M sees at once | Smaller m: φ and the threshold both rise (0.44 → 0.52 → 0.90 for m = 100 → 50 → 10). The decision barely changes until m = 10. |
| **level α** | the false-alarm rate we accept | Larger α means a lower threshold and more alarms. φ only jumps in steps of 1/m, so the threshold sits on one of those steps. |
| **tie rule** | official `≥` vs random tie-break | Matters only when φ̃ lands *exactly* on the threshold. Official: always an alarm. Tie-break: an alarm only with the right probability, so the false-alarm rate gets back to about α. |

Advanced (collapsed): **K** (draws), **τ** (temperature), **batch seed** (which random batch), **exact engine** (fast equivalent, off).

## Six "predict, then run" questions

**Q1. Borderline shift (s = 0.75): halve m from 100 to 50. What happens to D3M?**
Still alarms on 1.00 of batches.
1. Fewer points make each average noisier, so the max over K is higher. The threshold rises: 0.440 → 0.520.
2. φ̃ rises by the same amount: 0.527 → 0.604. The gap (about 0.08) stays, because it comes from *more borderline points*, not from m.
3. Only at m = 10 does it slip, to 0.84. Even there it beats KS (0.17) and BBSD (0.35).

**Q2. Set τ from 1 to 10 on the borderline shift. Better or worse?**
Worse: 1.00 → 0.47 (0.29 with tie-break).
1. Dividing scores by 10 makes every softmax close to 50/50.
2. Every point disagrees about half the time, borderline or not. The ID mean of φ rises from 0.41 to 0.65, and the threshold from 0.44 to 0.67.
3. The difference between normal and shifted batches shrinks. This matches App. C.3 of the paper.

**Q3. K = 10 instead of 5000. Does φ̃ go up or down? Does the alarm change?**
φ̃ goes down, but the alarm hardly changes.
1. The max of 10 draws is smaller than the max of 5000: the ID mean of φ falls from 0.41 to 0.31.
2. The threshold is built with the same K, so it falls too: 0.44 → 0.35.
3. Borderline detection stays at 1.00; the no-change false alarm rate is 0.13 vs 0.10. **K moves both sides of the test.**

**Q4. "Harmless: easier cases" at s = 0.25. Which detectors alarm?**
KS 1.00, BBSD 1.00, D3M 0.00; the accuracy *rises* to 0.97.
1. KS and BBSD ask "is anything different?". The inputs changed, so they alarm.
2. D3M only alarms if disagreement goes *up*. Points move away from the boundary, so φ̃ goes down: 0.31 against a threshold of 0.44.

**Q5. The bend at full strength: accuracy 0.85 → 0.62. Will D3M alarm? Will a bigger batch help?**
No. D3M alarms on 0.10 of batches, which is its normal false-alarm level. At s = 0.75, m = 500 gives 0.10 (vs 0.07 at m = 100).
1. The model is *confidently* wrong in the bend: its posterior is no wider there.
2. So φ̃ is the same as on normal data (mean 0.41 vs 0.41). There is no signal, and more data cannot amplify a signal that is zero.
3. On the harmless "lucky" mirror shift D3M alarms *more* often (0.18–0.23). KS alarms on 1.00 of both. This model is the hardest of 5 seeds: the 5-seed average is 0.34–0.42 (range 0.07–0.76).

**Q6. Why does D3M alarm on 10–20 % of batches when nothing changed, if α = 0.1?**
1. φ can only take the values j/m, so Φ has only 14 distinct values at m = 100.
2. The threshold lands on one of them, and many calibration rounds share it: 10.5 % of Φ is at or above the threshold at m = 100, and 15.3 % at m = 25.
3. With `≥`, every tie counts as an alarm. Live model at m = 25: 0.20 official vs 0.14 with tie-break. 5-seed average at m = 100: 0.15 vs 0.11.
4. The paper (Sec. 2.2) claims the false-alarm rate is α; that only holds for continuous scores.

## Say out loud

- "D3M is a **confidence monitor**: it alarms when the batch has more points the model itself is unsure about."
- "It stays quiet when data gets **easier**, where classic drift tests raise false alarms. That is its strength."
- "It is blind where the model is **confidently wrong**. That is the failure that matters most."
- "With the official `≥` rule, the false-alarm rate is above α because of **ties**; a random tie-break fixes it."

**Key terms:** posterior disagreement φ, quantile threshold, confidently-wrong extrapolation, ties.
