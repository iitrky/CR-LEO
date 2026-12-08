"""Stage 2: calibration (temperature, LTT, Mondrian), closed-loop evaluation, ablation and OOD."""
import sys, os, time, pickle, json, copy
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from crleo import data, sim, calib
from crleo.scenario import Cfg, generate
from crleo.model import _softmax
from scipy.stats import wilcoxon

R = os.path.join(os.path.dirname(__file__), "..", "results")
ALPHA_HO, ALPHA_ST, DELTA, DELTA_R = 0.10, 0.02, 0.05, 0.05
TEST = [300, 301, 302, 303]
ROB = dict(off=5.0, ttt=1.28)        # robust CHO configuration (fallback for CR-LEO+)
OOD_SEEDS = [400, 401]
only = sys.argv[1] if len(sys.argv) > 1 else "all"

_CAL = os.path.join(R, "cal.npz")
if not os.path.exists(_CAL):                      # regenerate the calibration log (deterministic seeds)
    print("results/cal.npz not found - regenerating from calibration episodes 200-202 ...", flush=True)
    _X, _M, _y, _z, _A, _U = data.collect([200, 201, 202], stride=1)
    np.savez_compressed(_CAL, X=_X, M=_M, y=_y, z=_z, acc=_A, must=_U)
cal = np.load(_CAL)
Xc, Mc, yc, zc, Ac, Uc = cal["X"], cal["M"], cal["y"], cal["z"], cal["acc"], cal["must"]
nb = len(yc) // 3
A = slice(0, nb)                       # temperature + grid start (batch 200)
B = np.arange(nb, len(yc))[::5]        # LTT / Mondrian, thinned to 5 s (batches 201-202)


# ------------------------------------------------------------------ wrappers
class GeoDrop:
    def __init__(self, m): self.m = m
    def predict(self, X, M): return self.m.predict(data.drop_geometry(X), M)


class SK:
    def __init__(self, kind, obj): self.kind, self.obj = kind, obj
    def feats(self, X):
        if self.kind == "dnn":
            mdl, mu, sd = self.obj; return (X.reshape(len(X), -1) - mu) / sd
        last = X[:, -1]; d4 = X[:, -1] - X[:, -5]; return np.concatenate([last, d4], 1)
    def predict(self, X, M):
        mdl = self.obj[0] if self.kind == "dnn" else self.obj
        P = mdl.predict_proba(self.feats(X)) * M
        P = P / P.sum(1, keepdims=True)
        return P, 1 - P[:, 0]


def load(name):
    return pickle.load(open(os.path.join(R, "models", f"model_{name}.pkl"), "rb"))


def calibrate(model, ts=True, X=None):
    """Return decision thresholds and calibration diagnostics for an AttnNet-like model."""
    X = Xc if X is None else X
    if ts:
        model.calibrate_temperature(X[A], Mc[A], yc[A], zc[A])
    else:
        model.T, model.Tz, model.bzs = 1.0, 1.0, 0.0
    P_a, q_a = model.predict(X[A], Mc[A])
    P, q = model.predict(X[B], Mc[B])
    y, z = yc[B], zc[B]
    sho = P[:, 1:].max(1); kho = P[:, 1:].argmax(1) + 1
    g_ho = calib.grid_start(P_a[:, 1:].max(1))
    g_st = calib.grid_start(P_a[:, 0])
    err_ho = (~Ac[B][np.arange(len(B)), kho]).astype(int)
    err_st = Uc[B].astype(int)
    lam_ho, tr_ho = calib.ltt_threshold(sho, err_ho, ALPHA_HO, DELTA / 2, g_ho)
    lam_st, tr_st = calib.ltt_threshold(P[:, 0], err_st, ALPHA_ST, DELTA / 2, g_st)
    tau = calib.mondrian_threshold(q[z == 1], DELTA_R)
    return dict(lam_ho=lam_ho, lam_st=lam_st, tau_r=tau, T=float(getattr(model, "T", 1)),
                n_cal=int(len(B)), n_pos=int((z == 1).sum()), tr_ho=tr_ho[-3:], tr_st=tr_st[-3:])


def calibrate_onpolicy(model, th, rounds=2, seeds=(201, 202, 203, 204), Xfun=None, a_ho=None, a_st=None, base=None):
    """Closed-loop (on-policy) LTT with user-clustered p-values.

    Round r runs CR-LEO with the thresholds of round r-1 on calibration episodes,
    logs (window, acceptability, must-leave, imminence, decision gate) and re-runs
    LTT / Mondrian on the on-policy log. Grid starts stay fixed from split A.
    """
    a_ho = ALPHA_HO if a_ho is None else a_ho; a_st = ALPHA_ST if a_st is None else a_st
    P_a, _ = model.predict(Xc[A] if Xfun is None else Xfun(Xc[A]), Mc[A])
    g_ho = calib.grid_start(P_a[:, 1:].max(1)); g_st = calib.grid_start(P_a[:, 0])
    hist = []
    for r in range(rounds):
        acc_ = {k: [] for k in "XMAUZGI"}
        for j, sd in enumerate(seeds):
            d = generate(Cfg(), sd)
            _, lg = sim.run(d, cr_policy(th, **(base or {})), seed=sd, model=model if Xfun is None else GeoDrop(model), log=True)
            X, M, y, z, ac, mu, gt, gr = data.windows(lg, 2)
            for k, v in zip("XMAUZGI", [X, M, ac, mu, z, gt, gr + 1000 * j]):
                acc_[k].append(v)
            del d
        X, M, ac, mu, z, gt, gr = [np.concatenate(acc_[k]) for k in "XMAUZGI"]
        P, q = model.predict(X if Xfun is None else Xfun(X), M)
        kho = P[:, 1:].argmax(1) + 1
        ar = np.arange(len(M))
        lam_ho, tr_ho = calib.ltt_threshold_cluster(P[:, 1:].max(1), (~ac[ar, kho]).astype(int),
                                                    gt & M[ar, kho], gr, a_ho, DELTA / 2, g_ho)
        lam_st, tr_st = calib.ltt_threshold_cluster(P[:, 0], mu.astype(int), gt, gr, a_st, DELTA / 2, g_st)
        tau = calib.mondrian_threshold(q[z == 1][::5], DELTA_R)
        th = dict(th, lam_ho=lam_ho, lam_st=lam_st, tau_r=tau, n_onpolicy=int(len(M)), n_users=int(len(np.unique(gr))))
        hist.append(dict(round=r + 1, lam_ho=lam_ho, lam_st=lam_st, tau_r=tau,
                         st_last=tr_st[-1], ho_last=tr_ho[-1] if tr_ho else None))
        print("  on-policy round", r + 1, hist[-1], flush=True)
    th["onpolicy_hist"] = hist
    return th


def ece(P, y, bins=15):
    conf = P.max(1); pred = P.argmax(1); acc = (pred == y)
    e = 0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def cr_policy(th, **kw):
    p = dict(kind="CR", lam_ho=th["lam_ho"] if th["lam_ho"] is not None else 2.0,
             lam_st=th["lam_st"] if th["lam_st"] is not None else 2.0, tau_r=th["tau_r"])
    p.update(kw); return p


def run_set(seeds, policies, cfg_kw=None, tag=""):
    cfg_kw = cfg_kw or {}
    out = {k: [] for k in policies}
    for s in seeds:
        cfg = Cfg(**cfg_kw)
        d = generate(cfg, s)
        m10, mn3 = sim.oracle_tables(d)
        ge = data.gnss_errors(cfg, s, d["n"] // sim.EPOCH) if cfg.gnss_loss else None
        for name, (pol, mdl) in policies.items():
            t = time.time()
            r = sim.run(d, pol, seed=s, model=mdl, m10=m10, mn3=mn3, gnss_err=ge)
            out[name].append(r)
            print(f"[{tag}] seed {s} {name:22s} HO {r['ho']:6.1f} HOF {r['hof']:5.2f} out {r['outage']:6.1f} "
                  f"E {r['energy']:6.1f} risk_ho {r.get('risk_ho', float('nan')):.3f} risk_st {r.get('risk_st', float('nan')):.3f} "
                  f"miss {r.get('relax_miss', float('nan')):.3f} ({time.time()-t:.0f}s)", flush=True)
        del d
    return out


KEYS = ["ho", "pp", "hof", "rlf", "outage", "lowsinr", "se", "energy", "e_meas", "e_sig", "e_ul",
        "ho_sat2ter", "ho_ter2sat", "ho_sat2sat", "ho_ter2ter", "proactive", "blocked", "relax_t"]


def summarise(out, ref="CHO"):
    S = {}
    for name, runs in out.items():
        pu = {k: np.concatenate([r["per_user"][k] for r in runs]) for k in KEYS}
        sea = np.concatenate([r["sea"] for r in runs]).astype(bool)
        row = {}
        for k in KEYS:
            v = pu[k]; n = len(v)
            row[k] = float(v.mean()); row[k + "_ci"] = float(1.96 * v.std(ddof=1) / np.sqrt(n))
            row[k + "_sea"] = float(v[sea].mean()); row[k + "_land"] = float(v[~sea].mean())
        row["pp_pct"] = 100 * row["pp"] / max(row["ho"], 1e-9)
        sel = [(r.get("risk_ho"), r.get("n_ho_sel", 0)) for r in runs if r.get("risk_ho") is not None]
        if sel:
            row["risk_ho"] = float(sum(a * b for a, b in sel) / sum(b for _, b in sel)); row["n_ho_sel"] = int(sum(b for _, b in sel))
        sel = [(r.get("risk_st"), r.get("n_st_sel", 0)) for r in runs if r.get("risk_st") is not None]
        if sel:
            row["risk_st"] = float(sum(a * b for a, b in sel) / sum(b for _, b in sel)); row["n_st_sel"] = int(sum(b for _, b in sel))
        mr = [r["relax_miss"] for r in runs if "relax_miss" in r]
        if mr:
            row["relax_miss"] = float(np.mean(mr)); row["relax_frac"] = float(np.mean([r["relax_frac"] for r in runs]))
        S[name] = row
        S[name]["_pu"] = pu
    if ref in S:
        for name in S:
            if name == ref: continue
            for k in ["ho", "hof", "outage", "energy", "rlf"]:
                a, b = S[name]["_pu"][k], S[ref]["_pu"][k]
                S[name][k + "_delta_pct"] = float(100 * (a.mean() - b.mean()) / max(b.mean(), 1e-9))
                try:
                    S[name][k + "_p"] = float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
                except ValueError:
                    S[name][k + "_p"] = 1.0
    for name in S: del S[name]["_pu"]
    return S


def save(obj, fn):
    json.dump(obj, open(os.path.join(R, fn), "w"), indent=1, default=float)


if __name__ == "__main__":
    t0 = time.time()
    crleo = load("crleo")
    th = calibrate(crleo)
    th_off = {k: v for k, v in th.items() if not k.startswith("tr")}
    th_rob = calibrate_onpolicy(crleo, dict(th), base=ROB)
    th = calibrate_onpolicy(crleo, th)
    th["offpolicy"] = th_off
    th["robust_fallback"] = {k: v for k, v in th_rob.items() if not k.startswith("tr")}
    P, q = crleo.predict(Xc[B], Mc[B])
    raw = copy.deepcopy(crleo); raw.T, raw.Tz, raw.bzs = 1.0, 1.0, 0.0
    Pr, _ = raw.predict(Xc[B], Mc[B])
    th["ece_raw"] = ece(Pr, yc[B]); th["ece_ts"] = ece(P, yc[B])
    th["acc"] = float((P.argmax(1) == yc[B]).mean())
    print("CR-LEO thresholds", {k: v for k, v in th.items() if not k.startswith("tr")}, flush=True)
    save(th, "calibration.json")

    # selective-risk curves on held-out test (behaviour-policy logs) for Fig. 4
    if only in ("all", "curves"):
        Xt, Mt, yt, zt, At, Ut = data.collect([TEST[0]], stride=5)
        Pt, qt = crleo.predict(Xt, Mt)
        lams = np.round(np.arange(0.30, 0.996, 0.005), 3)
        kho = Pt[:, 1:].argmax(1) + 1; sho = Pt[:, 1:].max(1)
        cur = dict(lam=lams.tolist(), ho_risk=[], ho_cov=[], st_risk=[], st_cov=[])
        for l in lams:
            eh = ~At[np.arange(len(yt)), kho]
            m = sho >= l; cur["ho_risk"].append(float(eh[m].mean()) if m.any() else None); cur["ho_cov"].append(float(m.mean()))
            m = Pt[:, 0] >= l; cur["st_risk"].append(float(Ut[m].mean()) if m.any() else None); cur["st_cov"].append(float(m.mean()))
        cur["relax_miss_test"] = float(((qt < th["tau_r"]) & (zt == 1)).sum() / max(1, (zt == 1).sum()))
        cur["ece_test"] = ece(Pt, yt); cur["acc_test"] = float((Pt.argmax(1) == yt).mean())
        cur["class_frac_test"] = (np.bincount(yt, minlength=4) / len(yt)).tolist()
        save(cur, "curves.json")

    dnn = SK("dnn", load("dnn")); hgb = SK("hgb", load("hgb"))
    th_nr = dict(lam_ho=0.5, lam_st=0.5, tau_r=0.5)
    raw_pol = cr_policy(th_nr)
    MAIN = {
        "A3-Std": (dict(kind="A3", off=3.0, ttt=0.32), None),
        "A3-Robust": (dict(kind="A3", off=5.0, ttt=1.28), None),
        "CHO": (dict(kind="CHO"), None),
        "CHO-Robust": (dict(kind="CHO", **ROB), None),
        "LEO-only": (dict(kind="CHO", layer="sat"), None),
        "Terrestrial-only": (dict(kind="CHO", layer="ter"), None),
        "KF-PHO": (dict(kind="KF", off=3.0, ttt=0.32), None),
        "DNN-PHO": (dict(kind="ML", lam_ho=0.5), dnn),
        "HGB-PHO": (dict(kind="ML", lam_ho=0.5), hgb),
        "CR-LEO w/o risk control": (raw_pol, raw),
        "CR-LEO": (cr_policy(th), crleo),
        "CR-LEO+ (CHO-Robust fallback)": (cr_policy(th_rob, **ROB), crleo),
    }
    if only in ("all", "main"):
        out = run_set(TEST, MAIN, tag="main")
        save(summarise(out), "main.json")
        print(f"main done {time.time()-t0:.0f}s", flush=True)

    if only in ("all", "abl"):
        ABL = {"CHO": MAIN["CHO"], "CR-LEO (full)": MAIN["CR-LEO"],
               "w/o risk control (λ=0.5)": MAIN["CR-LEO w/o risk control"]}
        nots = copy.deepcopy(crleo); th_nots = calibrate_onpolicy(nots, calibrate(nots, ts=False))
        ABL["w/o temperature scaling"] = (cr_policy(th_nots), nots)
        ABL["w/o proactive HO"] = (cr_policy(th, lam_ho=2.0), crleo)
        ABL["w/o stay blocking"] = (cr_policy(th, lam_st=None), crleo)
        ABL["w/o relaxation"] = (cr_policy(th, tau_r=None), crleo)
        ABL["A3 fallback instead of CHO"] = (cr_policy(th, fallback="A3"), crleo)
        extra = {}
        for nm, lab in [("onehead", "w/o imminence head"), ("noatt", "w/o temporal attention"), ("nogeo", "w/o ephemeris features")]:
            if os.path.exists(os.path.join(R, "models", f"model_{nm}.pkl")):
                m = load(nm)
                if nm == "nogeo":
                    thx = calibrate_onpolicy(m, calibrate(m, X=data.drop_geometry(Xc)), Xfun=data.drop_geometry); mm = GeoDrop(m)
                else:
                    thx = calibrate_onpolicy(m, calibrate(m)); mm = m
                ABL[lab] = (cr_policy(thx), mm); extra[lab] = thx
        for sd in [1, 2]:
            nm = f"crleo_s{sd}"
            if os.path.exists(os.path.join(R, "models", f"model_{nm}.pkl")):
                m = load(nm); thx = calibrate_onpolicy(m, calibrate(m))
                ABL[f"CR-LEO seed {sd}"] = (cr_policy(thx), m); extra[f"seed{sd}"] = thx
        extra["no_ts"] = th_nots
        save({k: {kk: vv for kk, vv in v.items() if not kk.startswith("tr")} for k, v in extra.items()}, "ablation_thresholds.json")
        for a_st, a_ho in [(0.01, 0.10), (0.05, 0.10), (0.02, 0.25)]:
            thx = calibrate_onpolicy(crleo, th, a_ho=a_ho, a_st=a_st)
            ABL[f"risk budget a_st={a_st}, a_HO={a_ho}"] = (cr_policy(thx), crleo); extra[f"budget_{a_st}_{a_ho}"] = thx
        out = run_set(TEST, ABL, tag="abl")
        save(summarise(out), "ablation.json")
        print(f"ablation done {time.time()-t0:.0f}s", flush=True)

    if only in ("all", "ood"):
        OODP = {k: MAIN[k] for k in ["A3-Std", "CHO", "CHO-Robust", "DNN-PHO", "CR-LEO w/o risk control", "CR-LEO",
                                     "CR-LEO+ (CHO-Robust fallback)"]}
        res = {}
        for tag, kw in [("in-distribution", {}),
                        ("faster LEO pass (450 km)", dict(h_sat=450.0, sat_sep=1100.0, plane_sep=750.0)),
                        ("unseen topology", dict(coast_amp=12.0, coast_per=50.0, coast_spacing=16.0, inland_spacing=20.0, h_coast=35.0)),
                        ("GNSS loss", dict(gnss_loss=True)),
                        ("measurement noise $\\times$3", dict(meas_sigma=3.0))]:
            out = run_set(OOD_SEEDS, OODP, cfg_kw=kw, tag=tag)
            res[tag] = summarise(out)
            save(res, "ood.json")
        print(f"ood done {time.time()-t0:.0f}s", flush=True)
