"""D3M: the alarm.

The idea: ask the model "how unsure are you about this batch?" and compare the
answer with how unsure it normally is.  Much more unsure than normal -> alarm.

From the model D3M only needs, for every dot, its two class scores as a mean
(mu) and a variance (var).  The variance says how unsure the model is about
each score.
    -> see src/model_vbll.py, function logit_dist (VBLLNet.logit_dist)
Note: the deployed model itself ignores the variance (predict uses only the
means).  D3M is the one that uses it: the variance is the "wobble" that
creates the random versions in step 2 below.

How D3M measures "unsure" for ONE batch of m dots (used before and after
deployment):

  1. The model's guess for each dot: the class with the higher mean score
     (ybar, the "pseudo-label").
  2. Make K = 5000 random versions of the scores: mean + random noise, with
     the noise sized by the variance.  Each dot gets its own noise.
  3. Turn each version into probabilities (softmax).  First divide the scores
     by the temperature tau: tau > 1 pushes the probabilities toward 50/50.
  4. Pick a label from those probabilities (a weighted coin flip).
  5. For each version k: the share of dots whose picked label differs from the
     model's guess.  This is the disagreement rate, DisRate(k).
  6. phi = the LARGEST disagreement rate over the K versions.

Near the line the picked label often differs from the guess, so a batch with
many borderline dots gets a high phi.

Calibrate (before deployment): do steps 1-6 for T = 1000 random batches of
  normal dots (from the validation set).  The 1000 phi values are Phi:
  "how much disagreement is normal".  Smaller batches give larger phi values,
  so there is a separate Phi for each batch size m.
Deploy: compute phi~ for the new batch the same way.  Alarm if phi~ >= the
  threshold, the value that only a fraction alpha of Phi reaches
  (alpha = 0.1: the 90th percentile of Phi).  The official code uses >=.

Two ways ("engines") to compute phi.  They give the same results:

* literal: steps 1-6 exactly as written above.  One calibration takes 4 s
  (m = 10) to 3.5 min (m = 500) on a laptop.  The notebook uses this engine;
  its Phi is computed in advance by precompute_phi.py and stored in
  results/phi_literal/ (see src/phi_store.py).
* exact: a maths shortcut, much faster; used by run_spike.py.
  Each dot has a fixed chance p_i that its picked label disagrees with the
  guess (high near the line, about 0 far away).  So instead of flipping
  5000 x m coins, we compute p_i once per dot and use probability rules to
  get the same phi directly (disagreement_prob, poisson_binomial_pmf,
  sample_max_of_K below).  tests/test_d3m.py checks that both engines agree.

Shapes: mu, var are [B, m, C]: B batches, m dots per batch, C = 2 classes.

The model can't check its own answers, because there are no labels. So D3M asks something it can check:

"If I wobble the model a little, how often does it change its mind?"

Dots where the model is sure: wobbling rarely changes the answer.
Dots where the model is unsure: wobbling changes the answer a lot.
"""
import numpy as np
import torch

# Memory limit: work in chunks of at most this many numbers (~80 MB).
_MAX_ELEMS = 20_000_000
# Random draws used to estimate p_i when there are more than 2 classes.
P_DRAWS = 2000


def softmax_classes_first(z):
    """Step 3: turn scores into probabilities that add up to 1 (softmax),
    written out by hand.  The classes are the FIRST dimension of z.
    Same result as torch.softmax, about 1.5x faster here.  Changes z in place.
    Formula: p_c = exp(z_c - max z) / sum over c' of exp(z_c' - max z)."""
    z.sub_(z.max(0, keepdim=True).values).exp_()
    return z.div_(z.sum(0, keepdim=True))


def sample_labels(probs, gen):
    """Step 4: pick one label per dot at random, using its probabilities
    (a weighted coin flip).  The classes are the FIRST dimension of probs.

    How: draw a random number u between 0 and 1.  With 2 classes: if u is
    below P(class 0) the label is 0, otherwise 1.  (Same as
    torch.distributions.Categorical, but written out.)
    """
    u = torch.rand(probs.shape[1:], generator=gen)
    cdf = probs.cumsum(0)
    return (u > cdf).sum(0).clamp(max=probs.shape[0] - 1)


def disagreement_rates(mu, var, K, temperature, gen, sample=True):
    """Steps 1-5, done literally, for B batches at once.
    mu, var: [B, m, C].  Returns DisRate(k) for every batch and version: [B, K].

    sample=False is a test variant (an "ablation"): skip the coin flip and
    take the class with the higher random score.  The paper (App. C.5) says
    this makes the disagreement almost vanish with VBLL.
    """
    mu_cf = mu.permute(2, 0, 1).unsqueeze(2)                   # [C, B, 1, m]
    sd_cf = var.sqrt().permute(2, 0, 1).unsqueeze(2)
    ybar = mu_cf.argmax(0)                                     # step 1: [B, 1, m]  for each dot, pick the class with the bigger mean score. This is the deployed model's answer, which D3M calls the pseudo-label.
    C, B, _, m = mu_cf.shape
    z = torch.randn((C, B, K, m), generator=gen)               # step 2: z = mu + sd * eps
    z.mul_(sd_cf).add_(mu_cf)
    if sample:
        z.div_(temperature)                                    # step 3: z / tau, softmax
        yhat = sample_labels(softmax_classes_first(z), gen)    # step 4: sample a label
    else:
        yhat = z.argmax(0)                                     # ablation: no label sampling
    # step 5: count disagreements as integers, divide in float64 so that phi
    # values are exactly j/m (the alarm rule phi >= threshold is sensitive to rounding)
    return (yhat != ybar).sum(-1).double() / m                 # [B, K]


def point_disagreement_literal(mu, var, n_draws, temperature, gen):
    """For each dot: its disagreement chance p_i, found by actually trying it.
    Make n_draws random versions of its scores, flip the coin each time, and
    count how often the label differs from the model's guess.
    mu, var: [n, C] -> np.ndarray [n].
    Used for the blue background map in the notebook."""
    out = []
    chunk = max(1, _MAX_ELEMS // (n_draws * mu.shape[-1]))
    for s in range(0, len(mu), chunk):
        # treat the chunk as ONE batch of m points and keep the per-point counts
        m_, v_ = mu[s:s + chunk], var[s:s + chunk]
        mu_cf, sd_cf = m_.T.unsqueeze(1), v_.sqrt().T.unsqueeze(1)   # [C, 1, n]
        z = torch.randn((m_.shape[1], n_draws, len(m_)), generator=gen).mul_(sd_cf).add_(mu_cf)
        yhat = sample_labels(softmax_classes_first(z.div_(temperature)), gen)   # [D, n]
        out.append((yhat != mu_cf.argmax(0)).double().mean(0))
    return torch.cat(out).numpy()


def disagreement_prob(mu, var, n_draws, temperature, gen, sample=True):
    """For each dot: the chance p_i that ONE random version's picked label
    disagrees with the model's guess.  mu, var: [n, C] -> np.ndarray [n].

    p_i is high near the line (up to 0.5) and about 0 far away.  The average
    p_i of a batch is the average DisRate; phi (the largest of K) sits a bit
    above it.  With 2 classes p_i is computed exactly with a formula
    (_disagreement_prob_binary); with more classes by trying n_draws times.
    sample=False: test variant without the coin flip.
    """
    if mu.shape[-1] == 2:
        return _disagreement_prob_binary(mu, var, temperature, sample)
    ybar = mu.argmax(-1)                                       # [n]
    chunk = max(1, _MAX_ELEMS // (n_draws * mu.shape[-1]))
    out = []
    for s in range(0, len(mu), chunk):
        m_, v_, y_ = mu[s:s + chunk], var[s:s + chunk], ybar[s:s + chunk]
        eps = torch.randn((n_draws,) + m_.shape, generator=gen)   # [D, n, C]
        z = m_ + v_.sqrt() * eps
        if sample:
            p_agree = torch.softmax(z / temperature, -1).gather(
                -1, y_.expand(n_draws, -1).unsqueeze(-1)).squeeze(-1)
        else:
            p_agree = (z.argmax(-1) == y_).float()
        out.append(1.0 - p_agree.mean(0))
    return torch.cat(out).numpy().astype(np.float64)


def _disagreement_prob_binary(mu, var, temperature, sample):
    """The exact formula for p_i with 2 classes (used by disagreement_prob).

    Idea: only the GAP D between the guessed class's score and the other
    score matters.  A big gap means the coin flip almost never disagrees;
    a gap near 0 means it disagrees about half the time.

    Maths: D is Gaussian, D ~ N(a, b) with a = |mu_1 - mu_0| and
    b = var_0 + var_1.  One coin flip disagrees with chance sigmoid(-D / tau),
    so p_i = the average of sigmoid(-D / tau) over D.  That average is
    computed with 64-point Gauss-Hermite quadrature (a standard, very
    accurate way to average over a Gaussian).  Without the coin flip (test
    variant): p_i = P(D < 0) = Phi(-a / sqrt(b)), Phi = the normal CDF.
    """
    from scipy.special import expit
    from scipy.stats import norm
    a = (mu[:, 1] - mu[:, 0]).abs().double().numpy()
    b = var.sum(-1).double().numpy()
    if not sample:
        return norm.cdf(-a / np.sqrt(b))
    x, w = np.polynomial.hermite_e.hermegauss(64)   # nodes/weights for N(0, 1)
    D = a[:, None] + np.sqrt(b)[:, None] * x[None, :]
    return (expit(-D / temperature) * w).sum(1) / np.sqrt(2 * np.pi)


def poisson_binomial_pmf(p):
    """The exact chances of getting 0, 1, 2, ..., m disagreements in a batch,
    when dot i disagrees with chance p_i (called a Poisson-binomial
    distribution).

    How: add one dot at a time.  It either agrees (chance 1 - p_i: the count
    stays) or disagrees (chance p_i: the count goes up by one).
    p: [B, m] -> [B, m+1]; entry j = the chance of exactly j disagreements.
    """
    B, m = p.shape
    pmf = np.zeros((B, m + 1))
    pmf[:, 0] = 1.0
    for i in range(m):
        pi = p[:, i:i + 1]
        old = pmf[:, :i + 2].copy()
        pmf[:, :i + 2] = old * (1.0 - pi)
        pmf[:, 1:i + 2] += old[:, :i + 1] * pi
    return pmf


def sample_max_of_K(pmf, K, rng):
    """Draw phi = the largest of K disagreement rates, without making K draws.

    Rule: the largest of K independent draws is <= j only if ALL K are <= j,
    so P(max <= j) = F(j)^K, where F(j) = P(one draw <= j).  Draw a random
    u between 0 and 1 and take the smallest j with F(j) >= u^(1/K).
    One value per row of pmf; returns j / m.
    """
    B, m1 = pmf.shape
    cdf = np.cumsum(pmf, axis=1)
    target = rng.random(B) ** (1.0 / K)
    j = np.minimum((cdf < target[:, None]).sum(1), m1 - 1)
    return j / (m1 - 1)


class D3M:
    """The monitor.  Use: calibrate(X_val, m) once per batch size m, then
    test(X, alpha) on each new batch.

    logit_fn:    the model's logit_dist (dots -> mean, variance).
    K:           random versions per batch (5000).
    temperature: tau (1).
    T:           number of calibration batches (1000).
    statistic:   "max" (the paper) or "mean" (test variant: the average
                 disagreement rate instead of the largest).
    sample:      True (the paper: coin flip) or False (test variant: no coin flip).
    engine:      "exact" (fast shortcut) or "literal" (steps 1-6 as written).
                 Both give the same results.
    """

    def __init__(self, logit_fn, K=5000, temperature=1.0, T=1000, seed=0,
                 statistic="max", sample=True, engine="exact"):
        self.logit_fn = logit_fn
        self.K, self.temperature, self.T = K, temperature, T
        self.statistic, self.sample, self.engine = statistic, sample, engine
        self.gen = torch.Generator().manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.Phi = {}  # batch size m -> the T calibration phi values

    # ---- building blocks ----------------------------------------------
    def point_probs(self, X):
        """The disagreement chance p_i of every dot in X (np.ndarray [n])."""
        mu, var = self.logit_fn(X)
        return disagreement_prob(mu, var, P_DRAWS, self.temperature, self.gen, self.sample)

    def _phi_from_p(self, p):
        """Exact engine: from the p_i of each batch to its phi.  p: [B, m] -> [B]."""
        if self.statistic == "mean":
            return p.mean(1)
        return sample_max_of_K(poisson_binomial_pmf(p), self.K, self.rng)

    def _phi_literal(self, mu, var):
        """Literal engine: phi of each batch by doing steps 2-6.
        mu, var: [B, m, C] -> [B]."""
        B, m, C = mu.shape
        chunk = max(1, _MAX_ELEMS // (self.K * m * C))
        out = []
        for i in range(0, B, chunk):
            rates = disagreement_rates(mu[i:i + chunk], var[i:i + chunk], self.K,
                                       self.temperature, self.gen, self.sample)
            out.append(rates.max(-1).values.numpy() if self.statistic == "max"
                       else rates.mean(-1).numpy())
        return np.concatenate(out)

    # ---- phi for query batches ------------------------------------------
    @torch.no_grad()
    def score_many(self, Xs):
        """phi~ for R new batches at once.  Xs: [R, m, 2] -> [R]."""
        R, m, d = Xs.shape
        flat = Xs.reshape(R * m, d)
        if self.engine == "literal":
            mu, var = self.logit_fn(flat)
            return self._phi_literal(mu.reshape(R, m, -1), var.reshape(R, m, -1))
        return self._phi_from_p(self.point_probs(flat).reshape(R, m))

    def score(self, X):
        """phi~ for one new batch X (shape [m, 2])."""
        return float(self.score_many(np.asarray(X)[None])[0])

    # ---- Calibrate ------------------------------------------------------
    @torch.no_grad()
    def calibrate(self, X_val, m):
        """Calibrate: build Phi for batch size m.

        Pick T random batches of m dots from the validation set (a dot may be
        picked more than once: "bootstrap") and compute phi for each.
        Speed trick: the model's output for each validation dot is computed
        once; each batch then just picks rows from it (same result).
        """
        idx = self.rng.integers(0, len(X_val), size=(self.T, m))   # [T, m]
        if self.engine == "literal":
            mu, var = self.logit_fn(X_val)
            t = torch.as_tensor(idx)
            self.Phi[m] = self._phi_literal(mu[t], var[t])
        else:
            if getattr(self, "_val_X", None) is not X_val:   # cache p_i of X_val
                self._val_X, self._val_p = X_val, self.point_probs(X_val)
            self.Phi[m] = self._phi_from_p(self._val_p[idx])
        return self.Phi[m]

    # ---- Deploy ---------------------------------------------------------
    def threshold(self, m, alpha):
        """The alarm line: the value that only a fraction alpha of Phi reaches
        (alpha = 0.1 -> the 90th percentile of Phi)."""
        return float(np.quantile(self.Phi[m], 1.0 - alpha))

    def p_value(self, phi, m, rng=None):
        """The tie-break fix: proposed by this project, NOT in the paper.

        Problem: phi can only be j/m (0, 0.01, 0.02, ... for m = 100), so many
        calibration values sit EXACTLY on the threshold.  The official rule
        (phi~ >= threshold) counts every such tie as an alarm, so it alarms
        more often than alpha.

        Fix: count how many Phi values are above phi~ and how many tie with
        it, and break the ties at random:
            p = (#{Phi > phi~} + U * (#{Phi == phi~} + 1)) / (T + 1),
            U = a random number between 0 and 1.
        Alarm if p <= alpha.  On normal data this alarms on a fraction alpha
        of batches, as intended.  Works on one phi or an array of them.
        rng: optional random generator for U.  The notebook seeds it with the
        batch seed, so the same batch always gets the same decision.
        """
        Phi = self.Phi[m]
        phi = np.asarray(phi, dtype=float)
        gt = (Phi[None, :] > phi.reshape(-1, 1)).sum(1)
        eq = (Phi[None, :] == phi.reshape(-1, 1)).sum(1)
        u = (rng or self.rng).random(len(gt))
        return ((gt + u * (eq + 1)) / (len(Phi) + 1)).reshape(phi.shape)

    def test(self, X, alpha):
        """Deploy: the official D3M decision for one new batch X.
        Returns (phi~, threshold, alarm).  Call calibrate(X_val, len(X)) first."""
        m = len(X)
        if m not in self.Phi:
            raise KeyError(f"calibrate for m={m} first")
        phi = self.score(X)
        thr = self.threshold(m, alpha)
        return phi, thr, bool(phi >= thr)
