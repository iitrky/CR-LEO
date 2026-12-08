import numpy as np
from crleo import calib


def test_ltt_binomial_controls_risk_on_iid_data():
    rng = np.random.default_rng(1)
    viol = 0
    grid = np.round(np.arange(0.99, 0.29, -0.01), 2)
    for rep in range(200):
        s = rng.random(4000)
        err = (rng.random(4000) < 0.25 * (1 - s)).astype(int)     # risk decreases with the score
        lam, _ = calib.ltt_threshold(s, err, alpha=0.05, delta=0.1, grid=grid)
        if lam is None:
            continue
        sel = s >= lam
        # true selective risk of the chosen threshold (analytic): E[0.25(1-s) | s >= lam]
        true = 0.25 * (1 - (1 + lam) / 2)
        viol += true > 0.05
    assert viol / 200 <= 0.1 + 0.05


def test_mondrian_threshold_coverage():
    rng = np.random.default_rng(2)
    miss = []
    for rep in range(300):
        q = rng.beta(5, 2, 500)
        tau = calib.mondrian_threshold(q, 0.05)
        miss.append((rng.beta(5, 2, 2000) < tau).mean())
    assert np.mean(miss) <= 0.05 + 0.005


def test_clustered_ltt_returns_none_when_risk_too_high():
    rng = np.random.default_rng(3)
    n = 2000
    s = rng.random(n); err = (rng.random(n) < 0.5).astype(int)
    g = np.repeat(np.arange(40), n // 40)
    lam, _ = calib.ltt_threshold_cluster(s, err, np.ones(n, bool), g, 0.02, 0.025, np.arange(0.99, 0.3, -0.01))
    assert lam is None
