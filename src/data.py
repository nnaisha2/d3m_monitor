"""The synthetic dataset used to test D3M.

To check whether an alarm went off at the right time, we
need to know whether the model REALLY got worse.  That needs the right answers labels.
Here we write the rule that decides the right answer ourselves, so we can always check.

The dataset:

* Each data point is two numbers (x1, x2): a dot on a 2-D graph.
* Training data: a round cloud of dots centred at (0, 0). A 2D Gaussian distribution (or normal distribution)
* The true dividing line (our rule): dots above it are class 1, below it class 0.
  It is flat (x2 = 0) up to x1 = 2, then curves upward.
  Almost no training dots (about 2%) lie right of x1 = 2, so the model never
  learns the curve.  It learns a flat line and keeps it flat everywhere.
* Dots close to the line get a partly random label (a coin flip right on
  the line, certain far away).  
  NOISE_W sets how wide this uncertain band is.
  Without this band the model is confident everywhere and D3M sees nothing
* Because we know the rule, we can compute the model's true accuracy on any
  batch exactly (expected_acok can u recuracy).

Shifts: ways the data can change after deployment.  Only the dots move; the
true line stays where it is.  s goes from 0 (no change) to 1 (full change).

* "harmful_boundary":      squash dots toward the line -> more borderline
                           dots -> accuracy drops (for any model).
* "harmful_extrapolation": slide dots right, into the curve.  The model's
  ("the bend")             flat line is wrong there, and the model is sure
                           of itself -> accuracy drops.
* "harmless_easier":       push dots away from the line -> clear-cut cases
                           -> accuracy goes up.
* "harmless_support":      move dots into the left half of the training
                           cloud -> accuracy stays the same.
* "harmless_luck":         slide dots left, outside the training cloud.
                           The model never saw this area, but the true line
                           is flat there too, so the model is right by luck.
                           A monitor without labels cannot know that.
"""
import numpy as np

BEND_START = 2.0   # x1 where the true line starts to curve
BEND = 1.0         # how sharply it curves
NOISE_W = 0.3      # width of the uncertain (coin-flip) band around the line

SHIFT_KINDS = ("none", "harmful_boundary", "harmful_extrapolation",
               "harmless_easier", "harmless_support", "harmless_luck")


def true_boundary(x1):
    """Height of the true line at position x1 (0 up to x1 = 2, then curving up)."""
    return BEND * np.clip(x1 - BEND_START, 0.0, None) ** 2


def true_prob(X): # label noise NOISE_W = 0.3 creates an uncertain region around the true boundary
    """For each dot: the chance that its true label is 1.
    About 1 far above the line, about 0 far below, 0.5 right on the line."""
    return 1.0 / (1.0 + np.exp(-(X[:, 1] - true_boundary(X[:, 0])) / NOISE_W))


def sample_labels(X, rng): # uses those probabilities to generate actual labels
    # In other words, it flips a weighted coin for every dot. This means even a point above the boundary can occasionally receive label 0.
    """Give each dot a true label (0 or 1): a weighted coin flip using true_prob."""
    return (rng.random(len(X)) < true_prob(X)).astype(np.int64)


def expected_accuracy(X, y_pred):
    """The model's true accuracy on the dots X, computed exactly from our rule.
    For each dot: the chance that the model's guess y_pred is the true label.
    Then the average over all dots.  No random labels are drawn, so there is
    no luck involved in this number."""
    p1 = true_prob(X)
    return float(np.mean(np.where(y_pred == 1, p1, 1.0 - p1)))


def sample_id(n, rng): # ID means in-distribution.
    """n new dots from the normal, training-like cloud around (0, 0)."""
    return rng.normal(size=(n, 2))   ## Generate n random dots, each having two coordinates, x1 and x2.


def apply_shift(X, kind, s):
    # The true decision boundary never changes. Only the positions of the dots change.
    """Move the dots X with one of the shifts described at the top of this file.
    s = 0: no move, s = 1: full move.  Returns a moved copy; X is unchanged."""
    X = X.copy()
    if kind == "none" or s == 0:
        return X
    if kind == "harmful_boundary":
        X[:, 1] *= 1.0 - 0.85 * s
    elif kind == "harmful_extrapolation":
        X[:, 0] += 4.0 * s
    elif kind == "harmless_easier":
        X[:, 1] += 2.5 * s * np.sign(X[:, 1])
    elif kind == "harmless_support":
        X[:, 0] = (1.0 - 0.5 * s) * X[:, 0] - 1.0 * s
    elif kind == "harmless_luck":
        X[:, 0] -= 4.0 * s
    else:
        raise ValueError(f"unknown shift kind {kind!r}; choose from {SHIFT_KINDS}")
    return X


def sample_query(m, kind, s, rng):
    """One batch of m new dots after deployment, plus their true labels.

    The monitors only ever see the dots X.  The labels y are only used by the
    oracle, to check whether an alarm should have gone off.
    """
    X = apply_shift(sample_id(m, rng), kind, s)
    return X, sample_labels(X, rng)


def make_splits(seed, n_train=2000, n_val=2000):
    """Make the two datasets, each a set of normal dots with their labels.

    * Training set (2000 dots): used to train the model.
    * Validation set (2000 dots): kept aside.  D3M uses it to learn what
      "normal" looks like (Calibrate), and KS / BBSD compare new batches
      against it.
    """
    rng = np.random.default_rng(seed)
    X_tr = sample_id(n_train, rng) # used to train the model.
    X_val = sample_id(n_val, rng) # kept separate and used by D3M to learn what normal data looks like.
    return X_tr, sample_labels(X_tr, rng), X_val, sample_labels(X_val, rng)
