import numpy as np
from crleo.model import AttnNet, grad_check


def test_gradients_match_finite_differences():
    assert grad_check() < 1e-4


def test_parameter_count_and_complexity():
    m = AttnNet(39)
    assert m.n_params() == 7109
    assert 7.0e4 < m.macs() < 7.5e4


def test_predict_respects_validity_mask():
    m = AttnNet(39, seed=0)
    m.mu = np.zeros(39); m.sd = np.ones(39)
    X = np.random.default_rng(0).normal(size=(5, 16, 39)).astype(np.float32)
    M = np.ones((5, 4), bool); M[:, 3] = False
    P, q = m.predict(X, M)
    assert np.allclose(P.sum(1), 1, atol=1e-5)
    assert np.all(P[:, 3] < 1e-6)
    assert np.all((q > 0) & (q < 1))
