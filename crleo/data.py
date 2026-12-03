"""Dataset construction from logged CHO runs (behaviour policy)."""
import numpy as np
from .scenario import Cfg, generate
from . import sim

GEOM_IDX = [2, 3, 4, 5]     # Doppler, elevation, geometry rate, TCA/distance (per candidate)


def gnss_errors(cfg, seed, E):
    """Degraded ephemeris-geometry features after GNSS loss at t = 300 s."""
    r = np.random.default_rng(seed + 777)
    U = cfg.n_users
    t = np.arange(E)
    grow = np.clip((t - 300) / 300.0, 0, None)[None]           # error grows after loss
    return dict(el=r.normal(0, 2.0, (U, E)) * grow, tca=r.normal(0, 10.0, (U, E)) * grow,
                dop=r.normal(0, 0.1, (U, E)) * grow, dist=r.normal(0, 1.0, (U, E)) * grow)


def collect(seeds, cfg_kw=None, stride=1):
    cfg_kw = cfg_kw or {}
    Xs, Ms, ys, zs, info, As, Us = [], [], [], [], [], [], []
    for s in seeds:
        cfg = Cfg(**cfg_kw)
        d = sim_d = generate(cfg, s)
        ge = gnss_errors(cfg, s, d["n"] // sim.EPOCH) if cfg.gnss_loss else None
        _, lg = sim.run(d, dict(kind="CHO"), seed=s, log=True, gnss_err=ge)
        X, M, y, z, ac, mu, _, _ = windows(lg, stride)
        Xs.append(X); Ms.append(M); ys.append(y); zs.append(z); As.append(ac); Us.append(mu)
        info.append(dict(seed=s, sea=np.repeat(d["users"]["sea"], len(y) // cfg.n_users)))
        del d, sim_d
    return (np.concatenate(Xs), np.concatenate(Ms), np.concatenate(ys), np.concatenate(zs),
            np.concatenate(As), np.concatenate(Us))


def windows(lg, stride=1):
    feat, valid, y, z = lg["feat"], lg["valid"], lg["y"], lg["z"]
    U, E, F = feat.shape
    es = np.arange(sim.W - 1, E - 31, stride)                 # leave 30 s for imminence label
    X = np.stack([feat[:, e - sim.W + 1:e + 1] for e in es], 1).reshape(-1, sim.W, F)
    M = valid[:, es].reshape(-1, sim.NC)
    return (X, M, y[:, es].reshape(-1), z[:, es].reshape(-1).astype(np.float32),
            lg["acc"][:, es].reshape(-1, sim.NC), lg["must"][:, es].reshape(-1),
            lg["gate"][:, es].reshape(-1), np.repeat(np.arange(U), len(es)))


def drop_geometry(X):
    X = X.copy()
    for j in range(sim.NC):
        for f in GEOM_IDX:
            X[..., j * sim.NF + f] = 0.0
    return X
