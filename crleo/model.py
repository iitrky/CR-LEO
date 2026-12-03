"""Two-head temporal-attention predictor (pure numpy, manual backprop + Adam)."""
import numpy as np


class AttnNet:
    def __init__(self, fdim, W=16, d=32, ncls=4, seed=0, attention=True, two_head=True):
        r = np.random.default_rng(seed)
        s = lambda a, b: r.normal(0, np.sqrt(2.0 / (a + b)), (a, b)).astype(np.float32)
        self.p = dict(We=s(fdim, d), be=np.zeros(d, np.float32), P=0.1 * s(W, d),
                      Wq=s(d, d), Wk=s(d, d), Wv=s(d, d),
                      W1=s(2 * d, d), b1=np.zeros(d, np.float32),
                      Wc=s(d, ncls), bc=np.zeros(ncls, np.float32),
                      wz=s(d, 1)[:, 0], bz=np.zeros(1, np.float32))
        self.d = d; self.att = attention; self.two = two_head
        self.T = 1.0; self.Tz = 1.0; self.bzs = 0.0
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.mu = None; self.sd = None

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def macs(self, W=16):
        f, d = self.p["We"].shape
        return W * f * d + 3 * W * d * d + 2 * W * d + 2 * d * d + d * 5

    # ------------------------------------------------------------ forward
    def forward(self, X, mask):
        p = self.p
        X = (X - self.mu) / self.sd
        pre = X @ p["We"] + p["be"] + p["P"]
        H = np.tanh(pre)
        hl = H[:, -1]
        if self.att:
            q = hl @ p["Wq"]; K = H @ p["Wk"]; V = H @ p["Wv"]
            s = np.einsum("bwd,bd->bw", K, q) / np.sqrt(self.d)
            s = s - s.max(1, keepdims=True)
            a = np.exp(s); a /= a.sum(1, keepdims=True)
        else:
            q = None; K = None; V = H @ p["Wv"]
            a = np.full(H.shape[:2], 1.0 / H.shape[1], np.float32)
        c = np.einsum("bw,bwd->bd", a, V)
        zc = np.concatenate([c, hl], 1)
        h1 = zc @ p["W1"] + p["b1"]
        g = np.maximum(h1, 0)
        logits = g @ p["Wc"] + p["bc"] + np.where(mask, 0, -1e4)
        zl = g @ p["wz"] + p["bz"][0]
        cache = (X, pre, H, hl, q, K, V, a, c, zc, h1, g)
        return logits, zl, cache

    def backward(self, cache, dlog, dz):
        p = self.p; X, pre, H, hl, q, K, V, a, c, zc, h1, g = cache
        gr = {}
        gr["Wc"] = g.T @ dlog; gr["bc"] = dlog.sum(0)
        gr["wz"] = g.T @ dz; gr["bz"] = np.array([dz.sum()], np.float32)
        dg = dlog @ p["Wc"].T + dz[:, None] * p["wz"][None]
        dh1 = dg * (h1 > 0)
        gr["W1"] = zc.T @ dh1; gr["b1"] = dh1.sum(0)
        dzc = dh1 @ p["W1"].T
        d = self.d
        dc = dzc[:, :d]; dhl = dzc[:, d:].copy()
        dV = a[:, :, None] * dc[:, None, :]
        gr["Wv"] = np.einsum("bwd,bwe->de", H, dV)
        dH = dV @ p["Wv"].T
        if self.att:
            da = np.einsum("bwd,bd->bw", V, dc)
            ds = a * (da - (a * da).sum(1, keepdims=True))
            dK = ds[:, :, None] * q[:, None, :] / np.sqrt(d)
            dq = np.einsum("bw,bwd->bd", ds, K) / np.sqrt(d)
            gr["Wq"] = hl.T @ dq; dhl += dq @ p["Wq"].T
            gr["Wk"] = np.einsum("bwd,bwe->de", H, dK)
            dH += dK @ p["Wk"].T
        else:
            gr["Wq"] = np.zeros_like(p["Wq"]); gr["Wk"] = np.zeros_like(p["Wk"])
        dH[:, -1] += dhl
        dpre = dH * (1 - H ** 2)
        gr["We"] = np.einsum("bwf,bwd->fd", X, dpre); gr["be"] = dpre.sum((0, 1))
        gr["P"] = dpre.sum(0)
        return gr

    def adam(self, gr, lr=2e-3, b1=0.9, b2=0.999, wd=1e-5):
        self.t += 1
        for k in self.p:
            gk = gr[k] + wd * self.p[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t); vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

    # ------------------------------------------------------------ training
    def fit(self, X, M, y, z, epochs=12, bs=256, lr=2e-3, lam_z=0.5, seed=0, verbose=True):
        r = np.random.default_rng(seed)
        flat = X.reshape(-1, X.shape[-1])
        self.mu = flat.mean(0); self.sd = flat.std(0) + 1e-3
        cnt = np.bincount(y, minlength=4).astype(float)
        wcls = (cnt.sum() / (4 * np.maximum(cnt, 1))) ** 0.5   # sqrt inverse-frequency weights
        pw = ((z == 0).sum() / max(1, (z == 1).sum())) ** 0.5
        n = len(y)
        for ep in range(epochs):
            idx = r.permutation(n); tot = 0
            lr_e = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)))
            for i in range(0, n, bs):
                b = idx[i:i + bs]
                lo, zl, cache = self.forward(X[b], M[b])
                P = np.exp(lo - lo.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
                w = wcls[y[b]]; W_ = w.sum()
                oh = np.eye(4, dtype=np.float32)[y[b]]
                dlog = (P - oh) * (w / W_)[:, None]
                sz = 1 / (1 + np.exp(-zl))
                wz = np.where(z[b] == 1, pw, 1.0)
                dz = lam_z * (sz - z[b]) * wz / wz.sum() if self.two else np.zeros_like(zl)
                ce = -(w * np.log(P[np.arange(len(b)), y[b]] + 1e-9)).sum() / W_
                tot += ce * len(b)
                gr = self.backward(cache, dlog.astype(np.float32), dz.astype(np.float32))
                self.adam(gr, lr=lr_e)
            if verbose:
                print(f"  epoch {ep+1}/{epochs} wCE {tot/n:.4f}", flush=True)

    def raw(self, X, M, bs=4096):
        L, Z = [], []
        for i in range(0, len(X), bs):
            lo, zl, _ = self.forward(X[i:i + bs], M[i:i + bs]); L.append(lo); Z.append(zl)
        return np.concatenate(L), np.concatenate(Z)

    def calibrate_temperature(self, X, M, y, z):
        lo, zl = self.raw(X, M)
        best = (1e9, 1.0)
        for T in np.exp(np.linspace(np.log(0.3), np.log(5), 80)):
            P = _softmax(lo / T); nll = -np.log(P[np.arange(len(y)), y] + 1e-12).mean()
            best = min(best, (nll, T))
        self.T = best[1]
        best = (1e9, 1.0, 0.0)
        for T in np.exp(np.linspace(np.log(0.3), np.log(5), 40)):
            for b in np.linspace(-3, 3, 25):
                s = 1 / (1 + np.exp(-(zl / T + b)))
                nll = -(z * np.log(s + 1e-12) + (1 - z) * np.log(1 - s + 1e-12)).mean()
                best = min(best, (nll, T, b))
        self.Tz, self.bzs = best[1], best[2]
        return self.T, self.Tz

    def predict(self, X, M):
        lo, zl, _ = self.forward(X, M)
        P = _softmax(lo / self.T)
        q = 1 / (1 + np.exp(-(zl / self.Tz + self.bzs)))
        if not self.two:                       # single-head ablation: imminence from P(stay)
            q = 1 - P[:, 0]
        return P, q


def _softmax(x):
    x = x - x.max(1, keepdims=True); e = np.exp(x); return e / e.sum(1, keepdims=True)


def grad_check():
    r = np.random.default_rng(1)
    m = AttnNet(7, W=5, d=6, seed=1)
    m.mu = np.zeros(7); m.sd = np.ones(7)
    X = r.normal(size=(3, 5, 7)).astype(np.float64); M = np.ones((3, 4), bool)
    for k in m.p: m.p[k] = m.p[k].astype(np.float64)
    y = np.array([0, 2, 1]); z = np.array([1., 0, 1])

    def loss():
        lo, zl, c = m.forward(X, M)
        P = _softmax(lo); s = 1 / (1 + np.exp(-zl))
        L = -np.log(P[np.arange(3), y]).mean() - 0.5 * (z * np.log(s) + (1 - z) * np.log(1 - s)).mean()
        return L, lo, zl, c, P, s
    L, lo, zl, c, P, s = loss()
    gr = m.backward(c, (P - np.eye(4)[y]) / 3, 0.5 * (s - z) / 3)
    err = 0
    for k in ["We", "Wq", "Wk", "Wv", "W1", "Wc", "wz", "P"]:
        idx = tuple(r.integers(0, n) for n in m.p[k].shape)
        old = m.p[k][idx]; m.p[k][idx] = old + 1e-6; Lp = loss()[0]; m.p[k][idx] = old - 1e-6; Lm = loss()[0]; m.p[k][idx] = old
        num = (Lp - Lm) / 2e-6; err = max(err, abs(num - gr[k][idx]) / (abs(num) + abs(gr[k][idx]) + 1e-9))
    return err
