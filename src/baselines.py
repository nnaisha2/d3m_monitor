"""The detectors D3M is compared with.

* KS and BBSD: classic drift tests.  They ask "do the new dots look different
  from the normal ones?", so they alarm on ANY change, harmful or not.
  Both compare the new batch with the validation set, so (unlike D3M) they
  need normal data at deployment time.
* Oracle: cheats by using the true labels (impossible in practice).  It shows
  when an alarm SHOULD go off.
"""
import numpy as np
from scipy.stats import ks_2samp


def ks_features(X_ref, X, alpha):
    """KS test on the dots themselves.

    For each of the 2 numbers (x1, then x2): are the new values spread out
    differently from the normal ones?  (KS = Kolmogorov-Smirnov, a standard
    test for "do these two samples come from different distributions?")
    Because 2 tests are run, each must pass a stricter level alpha / 2
    (Bonferroni correction), so the overall false alarm rate stays at alpha.
    Returns (smallest p-value, alarm).
    """
    d = X.shape[1]
    pvals = [ks_2samp(X_ref[:, j], X[:, j]).pvalue for j in range(d)]
    p_min = float(min(pvals))
    return p_min, p_min < alpha / d


def bbsd(P_ref, P, alpha):
    """BBSD (Black-Box Shift Detection; Lipton et al. 2018, Rabanser et al. 2019).

    The same KS test, but on the model's predicted probabilities instead of
    the dots.  With 2 classes, P(class 1) says everything (P(class 0) is
    1 minus it), so only that column is tested.
    Returns (smallest p-value, alarm).
    """
    C = P.shape[1]
    cols = [1] if C == 2 else list(range(C))
    pvals = [ks_2samp(P_ref[:, c], P[:, c]).pvalue for c in cols]
    p_min = float(min(pvals))
    return p_min, p_min < alpha / len(cols)


def oracle(y_true, y_pred, id_acc, drop=0.05):
    """Uses the TRUE labels (not available in practice): alarm if the batch's
    accuracy is more than `drop` (5 points) below normal accuracy.
    The reference for when an alarm should go off.
    Returns (batch accuracy, alarm)."""
    acc = float(np.mean(y_true == y_pred))
    return acc, acc < id_acc - drop
