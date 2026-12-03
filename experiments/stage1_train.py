"""Stage 1: collect behaviour-policy data, train CR-LEO predictor, ablation variants and ML baselines."""
import sys, os, time, pickle, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from crleo import data, sim
from crleo.model import AttnNet
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

OUT = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(OUT, exist_ok=True)
MOD = os.path.join(OUT, "models"); os.makedirs(MOD, exist_ok=True)
TRAIN = list(range(100, 108)); CAL = [200, 201, 202]

t0 = time.time()
Xtr, Mtr, ytr, ztr, _, _ = data.collect(TRAIN, stride=2)
print("train", Xtr.shape, np.bincount(ytr) / len(ytr), ztr.mean(), f"{time.time()-t0:.0f}s", flush=True)
Xca, Mca, yca, zca, Aca, Uca = data.collect(CAL, stride=1)
print("cal", Xca.shape, f"{time.time()-t0:.0f}s", flush=True)
np.savez_compressed(os.path.join(OUT, "cal.npz"), X=Xca, M=Mca, y=yca, z=zca, acc=Aca, must=Uca)
stats = dict(n_train=int(len(ytr)), n_cal=int(len(yca)), train_class_frac=(np.bincount(ytr, minlength=4) / len(ytr)).tolist(),
             train_z=float(ztr.mean()))


def train_attn(name, X, att=True, two=True, seed=0):
    fn = os.path.join(MOD, f"model_{name}.pkl")
    if os.path.exists(fn):
        print(name, "exists, skipping", flush=True); return pickle.load(open(fn, "rb"))
    m = AttnNet(X.shape[-1], seed=seed, attention=att, two_head=two)
    t = time.time(); m.fit(X, Mtr, ytr, ztr, epochs=14, seed=seed)
    print(name, "trained", f"{time.time()-t:.0f}s", flush=True)
    pickle.dump(m, open(os.path.join(MOD, f"model_{name}.pkl"), "wb"))
    return m


m = train_attn("crleo", Xtr)
stats["params"] = m.n_params(); stats["macs"] = m.macs()
for sd in [1, 2]:
    train_attn(f"crleo_s{sd}", Xtr, seed=sd)
train_attn("noatt", Xtr, att=False)
train_attn("onehead", Xtr, two=False)
train_attn("nogeo", data.drop_geometry(Xtr))

# ---- ML baselines (flattened inputs, uncalibrated)
rs = np.random.default_rng(0); sub = rs.choice(len(ytr), 80000, replace=False)
Xf = Xtr[sub].reshape(len(sub), -1)
t = time.time()
dnn = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True, random_state=0)
mu, sd_ = Xf.mean(0), Xf.std(0) + 1e-3
dnn.fit((Xf - mu) / sd_, ytr[sub]); print("dnn", f"{time.time()-t:.0f}s", flush=True)
pickle.dump((dnn, mu, sd_), open(os.path.join(MOD, "model_dnn.pkl"), "wb"))


def hgb_feats(X):
    last = X[:, -1]; d4 = X[:, -1] - X[:, -5]
    return np.concatenate([last, d4], 1)


t = time.time()
hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
hgb.fit(hgb_feats(Xtr[sub]), ytr[sub]); print("hgb", f"{time.time()-t:.0f}s", flush=True)
pickle.dump(hgb, open(os.path.join(MOD, "model_hgb.pkl"), "wb"))
json.dump(stats, open(os.path.join(OUT, "train_stats.json"), "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
