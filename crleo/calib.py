"""Learn-then-Test (fixed-sequence, exact binomial p-values) and Mondrian conformal thresholds."""
import numpy as np
from scipy.stats import binom


def binom_pval(k, n, alpha):
    """p-value for H0: selective risk > alpha, given k errors among n selections."""
    if n == 0:
        return 1.0
    return float(binom.cdf(k, n, alpha))


def ltt_threshold(score, err, alpha, delta, grid):
    """Fixed-sequence testing along a data-independent descending grid.

    Returns the smallest lambda whose null was rejected (all earlier ones
    rejected too) or None if the first hypothesis is not rejected.
    """
    lam_ok = None; trace = []
    for lam in grid:
        sel = score >= lam
        n = int(sel.sum()); k = int(err[sel].sum())
        p = binom_pval(k, n, alpha)
        trace.append((float(lam), n, k, p))
        if p <= delta:
            lam_ok = float(lam)
        else:
            break
    return lam_ok, trace


def grid_start(score_tr, min_sel=200, hi=0.995, lo=0.30, step=0.005):
    """Choose the start of the sequence on TRAINING data only (keeps LTT valid)."""
    grid = np.round(np.arange(hi, lo - 1e-9, -step), 4)
    for i, lam in enumerate(grid):
        if (score_tr >= lam).sum() >= min_sel:
            return grid[i:]
    return grid[-1:]


def mondrian_threshold(q_pos, delta_r):
    """Class-conditional (z = 1) conformal lower threshold: P(q < tau | z=1) <= delta_r."""
    q = np.sort(q_pos); n = len(q)
    k = int(np.floor(delta_r * (n + 1)))
    if k < 1:
        return 0.0
    return float(q[k - 1])


def ltt_threshold_cluster(score, err, gate, groups, alpha, delta, grid):
    """Fixed-sequence LTT with user-clustered (CLT) p-values.

    Epochs of one trajectory are dependent, so the exchangeable unit is the user.
    For each user g: D_g = (#err&sel - alpha * #sel) / #epochs. H0: E[D] > 0
    (selective risk above alpha). p = Phi(mean(D) / se(D)).
    """
    from scipy.stats import norm
    ug, inv = np.unique(groups, return_inverse=True)
    G = len(ug); n_g = np.bincount(inv, minlength=G).astype(float)
    lam_ok = None; trace = []
    for lam in grid:
        sel = gate & (score >= lam)
        s_g = np.bincount(inv, weights=sel, minlength=G)
        e_g = np.bincount(inv, weights=sel & (err > 0), minlength=G)
        D = (e_g - alpha * s_g) / n_g
        m, se = D.mean(), D.std(ddof=1) / np.sqrt(G)
        p = float(norm.cdf(m / se)) if se > 0 else (0.0 if m < 0 else 1.0)
        trace.append((float(lam), int(sel.sum()), int((sel & (err > 0)).sum()), p))
        if p <= delta:
            lam_ok = float(lam)
        else:
            break
    return lam_ok, trace
