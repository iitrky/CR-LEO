"""Closed-loop handover engine on top of a generated scenario.

States: 0 CONNECTED, 1 PREP (waiting for HO command), 2 INTERRUPTION
(executing HO / RACH), 3 RE-ESTABLISHMENT (after RLF / HOF).
"""
import numpy as np

QOUT = -8.0
DT = 0.1
EPOCH = 10            # steps per decision epoch (1 s)
TM = 2                # measurement period Tm = 0.2 s
A_L3 = 0.5            # L3 filter coefficient, k = 4
TPP = 5.0             # ping-pong window [s]
W = 16                # history window [epochs]
NC = 4                # candidate list size (serving + 3)
NF = 9                # per-candidate features
NG = 3                # global features
FDIM = NC * NF + NG

EN = dict(intra=0.6e-3, inter=2.0e-3, mr_ter=3e-3, mr_sat=10e-3, ho_ter=25e-3,
          ho_sat=80e-3, prep=5e-3, reest=150e-3, p_ul_ter=0.4, p_ul_sat=1.0,
          rate_ul=20e3, b_ul_ter=5e6, b_ul_sat=1.08e6)


# ------------------------------------------------------------------ oracle
def oracle_tables(d, horizon=100, short=30):
    """Mean future SINR over 10 s and min over 3 s, at epoch resolution."""
    s = np.where(d["elig"], d["sinr"], -30.0).astype(np.float32)
    U, n, N = s.shape
    E = n // EPOCH
    cs = np.concatenate([np.zeros((U, 1, N), np.float32), np.cumsum(s, 1)], 1)
    m10 = np.empty((U, E, N), np.float32); mn3 = np.empty((U, E, N), np.float32)
    for e in range(E):
        a = e * EPOCH + 1; b = min(n, a + horizon); c = min(n, a + short)
        if a >= n:
            m10[:, e] = s[:, -1]; mn3[:, e] = s[:, -1]; continue
        m10[:, e] = (cs[:, b] - cs[:, a]) / (b - a)
        mn3[:, e] = s[:, a:c].min(1)
    return m10, mn3


def oracle_label(m10, mn3, serv, cand, valid, margin=3.0):
    """y in {0..3}: 0 = stay, k = hand over to candidate rank k."""
    U = serv.shape[0]
    ms = m10[np.arange(U), serv]
    must = mn3[np.arange(U), serv] < QOUT + 2
    mc = np.where(valid[:, 1:], np.take_along_axis(m10, cand[:, 1:], 1), -99)
    k = mc.argmax(1); best = mc.max(1)
    go = (best > ms + margin) | (must & (best > ms))
    return np.where(go, k + 1, 0)


def decision_errors(m10, mn3, serv, cand, valid):
    """Operational error semantics used for risk control.
    acc[:, k]: handing over to candidate k is acceptable (target not worse on the
    10-s mean and not falling below Qout+2 dB within 3 s).
    must: staying is wrong (serving falls below Qout+2 dB within 3 s -> outage risk)."""
    U = serv.shape[0]; ar = np.arange(U)
    ms = m10[ar, serv]
    mc = np.take_along_axis(m10, cand, 1); nc = np.take_along_axis(mn3, cand, 1)
    acc = valid & (mc >= ms[:, None]) & (nc >= QOUT + 2)
    acc[:, 0] = False
    must = mn3[ar, serv] < QOUT + 2
    return acc, must


# ------------------------------------------------------------------ engine
def run(d, pol, seed=0, model=None, log=False, m10=None, mn3=None, gnss_err=None):
    cfg = d["cfg"]; G = d["G"]; N = d["N"]; n = d["n"]
    U = cfg.n_users
    rng = np.random.default_rng(10_000 + seed)
    is_sat = np.arange(N) >= G
    allowed = np.ones(N, bool)
    if pol.get("layer") == "sat":
        allowed[:G] = False
    if pol.get("layer") == "ter":
        allowed[G:] = False
    sea = d["users"]["sea"]
    ffsig = np.where(is_sat[None], cfg.ff_sat, np.where(sea[:, None], cfg.ff_sea, cfg.ff_land))
    msig = np.full((U, N), cfg.meas_sigma)
    if cfg.gnss_loss:
        msig[:, G:] = np.sqrt(cfg.meas_sigma ** 2 + 2.0 ** 2)
    if m10 is None:
        m10, mn3 = oracle_tables(d)
    E = n // EPOCH
    kind = pol["kind"]
    ar = np.arange(U)

    # ---- state
    el0 = d["elig"][:, 0] & allowed
    q0 = np.where(el0, d["sinr"][:, 0], -99)
    serv = q0.argmax(1)
    F = np.where(d["elig"][:, 0], d["sinr"][:, 0], -40.0).astype(np.float64)
    Fr = np.where(d["elig"][:, 0], d["rsrp"][:, 0], -140.0).astype(np.float64)
    state = np.zeros(U, int); t_evt = np.zeros(U, int); tgt = np.full(U, -1)
    t310 = np.zeros(U); ttt = np.zeros((U, N)); prep = np.zeros((U, N), bool)
    last_ho = np.full(U, -1e9); prev_serv = np.full(U, -1)
    block = np.zeros(U, bool); relax = np.zeros(U, bool)
    # KF state
    if kind == "KF":
        kl = F.copy(); ks = np.zeros((U, N)); p11 = np.ones((U, N)) * 4; p12 = np.zeros((U, N)); p22 = np.ones((U, N))
    hist = np.zeros((U, W, FDIM), np.float32)
    # ---- counters
    M = {k: np.zeros(U) for k in ["ho", "ho_sat2ter", "ho_ter2sat", "ho_sat2sat", "ho_ter2ter",
                                  "pp", "hof", "rlf", "outage", "lowsinr", "se", "e_meas", "e_sig",
                                  "e_ul", "relax_t", "proactive", "blocked"]}
    lg = {k: [] for k in ["feat", "cand", "valid", "y", "serv", "acc", "must", "gate"]} if log else None
    dec = {"ho_sel": [], "ho_err": [], "st_sel": [], "st_err": [], "relax": [], "y": [], "q": []}
    y_track = np.zeros((U, E), int)
    must_track = np.zeros((U, E), bool)

    def start_ho(mask, target, cmd):
        """mask: users starting HO; cmd: needs command over serving link."""
        nonlocal state, t_evt, tgt
        if not mask.any():
            return
        sat_s = is_sat[serv]
        M["e_sig"][mask] += np.where(sat_s[mask], EN["mr_sat"], EN["mr_ter"])
        tgt[mask] = target[mask]
        pd = np.where(sat_s, 2, 1)
        idt = np.where(is_sat[target], 2, 1)
        state[mask & cmd] = 1
        t_evt[mask & cmd] = k + pd[mask & cmd]
        m2 = mask & ~cmd
        state[m2] = 2
        t_evt[m2] = k + idt[m2]
        ttt[mask] = 0

    for k in range(n):
        el = d["elig"][:, k] & allowed[None]
        sinr_t = d["sinr"][:, k]
        inst = sinr_t + rng.standard_normal((U, N)) * ffsig
        # L1 averages 4 SSB bursts per period: residual fast fading std halves
        meas = sinr_t + 0.5 * (inst - sinr_t) + rng.standard_normal((U, N)) * msig
        rmeas = d["rsrp"][:, k] + rng.standard_normal((U, N)) * msig
        # ---------------- measurements + L3 filtering
        if k % TM == 0:
            occ_n = (~relax) | (k % (TM * pol.get("kappa", 4)) == 0)
            upd = el & occ_n[:, None]
            upd[ar, serv] = d["elig"][ar, k, serv]
            newly = upd & (F <= -39.9)
            F = np.where(newly, meas, np.where(upd, (1 - A_L3) * F + A_L3 * meas, F))
            Fr = np.where(newly, rmeas, np.where(upd, (1 - A_L3) * Fr + A_L3 * rmeas, Fr))
            lay_s = is_sat[serv]
            has_intra = np.where(lay_s, allowed[G:].any(), allowed[:G].any())
            has_inter = np.where(lay_s, allowed[:G].any(), allowed[G:].any())
            M["e_meas"] += occ_n * (has_intra * EN["intra"] + has_inter * EN["inter"])
        F = np.where(el | (np.arange(N)[None] == serv[:, None]), F, -40.0)
        Fr = np.where(el | (np.arange(N)[None] == serv[:, None]), Fr, -140.0)
        if kind == "KF":
            # local linear trend KF on filtered SINR (per node)
            kl = kl + ks * DT; p11 = p11 + 2 * DT * p12 + DT * DT * p22 + 0.05; p12 = p12 + DT * p22; p22 = p22 + 0.005
            S_ = p11 + 2.0; k1 = p11 / S_; k2 = p12 / S_; r = F - kl
            kl = kl + k1 * r; ks = ks + k2 * r
            p22 = p22 - k2 * p12; p12 = p12 - k1 * p12; p11 = p11 - k1 * p11
            reset = F <= -39.9
            kl = np.where(reset, F, kl); ks = np.where(reset, 0, ks)
        relax_now = relax.copy()
        M["relax_t"] += relax_now * DT

        # ---------------- epoch-level decision
        if k % EPOCH == 0:
            e = k // EPOCH
            Fn = np.where(el, F, -99.0); Fn[ar, serv] = -99.0
            order = np.argsort(-Fn, 1)[:, :NC - 1]
            cand = np.concatenate([serv[:, None], order], 1)
            valid = np.concatenate([np.ones((U, 1), bool), np.take_along_axis(Fn, order, 1) > -98], 1)
            feat = build_features(d, k, F, Fr, cand, valid, serv, relax, gnss_err)
            hist = np.roll(hist, -1, 1); hist[:, -1] = feat
            y = oracle_label(m10[:, e], mn3[:, e], serv, cand, valid)
            y_track[:, e] = y
            acc, must = decision_errors(m10[:, e], mn3[:, e], serv, cand, valid)
            must_track[:, e] = must
            if log:
                lg["acc"].append(acc); lg["must"].append(must)
                lg["gate"].append((state == 0) & (F[ar, serv] > QOUT + 3))
                lg["feat"].append(feat); lg["cand"].append(cand); lg["valid"].append(valid)
                lg["y"].append(y); lg["serv"].append(serv.copy())
            block[:] = False; relax[:] = False
            if kind in ("CR", "ML") and e >= W - 1:
                P, q = model.predict(hist, valid)          # P: (U,4) calibrated, q: (U,)
                conn = state == 0
                pho = P[:, 1:].max(1); kho = P[:, 1:].argmax(1) + 1
                ho = conn & (pho >= pol["lam_ho"]) & valid[ar, kho]
                target = cand[ar, kho]
                cmd = ~prep[ar, target] if kind == "CR" else np.ones(U, bool)
                if kind == "ML":
                    cmd = ~prep[ar, target]
                start_ho(ho, target, cmd)
                M["proactive"] += ho
                dec["ho_sel"].append(ho.sum()); dec["ho_err"].append((ho & ~acc[ar, kho]).sum())
                if pol.get("lam_st", None) is not None:
                    guard = F[ar, serv] > QOUT + 3
                    st = conn & ~ho & (P[:, 0] >= pol["lam_st"]) & guard
                    block[:] = st
                    M["blocked"] += st
                    dec["st_sel"].append(st.sum()); dec["st_err"].append((st & must).sum())
                if pol.get("tau_r", None) is not None:
                    Fo = np.where(el, F, -99.0); Fo[ar, serv] = -99.0
                    lead = F[ar, serv] - Fo.max(1)
                    relax[:] = conn & (q < pol["tau_r"]) & (lead > 3.0)
                dec["relax"].append(relax.copy()); dec["q"].append(q)

        # ---------------- radio link monitoring / outage accounting
        s_inst = inst[ar, serv]
        connected = (state == 0) | (state == 1)
        bad = connected & (s_inst < QOUT)
        t310 = np.where(bad, t310 + DT, 0.0)
        M["outage"] += (~connected | bad) * DT
        M["lowsinr"] += (~connected | (s_inst < -3)) * DT
        se = np.where(connected & ~bad, np.minimum(np.log2(1 + 10 ** (s_inst / 10)), 7.4), 0)
        M["se"] += se * DT
        se_ul = np.maximum(np.log2(1 + 10 ** ((s_inst - 3) / 10)), 0.05)
        bw = np.where(is_sat[serv], EN["b_ul_sat"], EN["b_ul_ter"])
        pw = np.where(is_sat[serv], EN["p_ul_sat"], EN["p_ul_ter"])
        M["e_ul"] += connected * pw * np.minimum(1, EN["rate_ul"] / (bw * se_ul)) * DT
        rlf = connected & (t310 >= 1.0)
        if rlf.any():
            M["rlf"] += rlf
            early = rlf & ((k * DT - last_ho) <= 1.0)
            M["hof"] += early
            state[rlf] = 3; tgt[rlf] = -1
            t_evt[rlf] = k + 10; t310[rlf] = 0

        # ---------------- pending procedures
        due = (state == 1) & (t_evt <= k)
        if due.any():
            fail = due & (s_inst < QOUT)                 # too-late: command lost
            M["hof"] += fail
            state[fail] = 3; t_evt[fail] = k + 10
            ok = due & ~fail
            state[ok] = 2
            t_evt[ok] = k + np.where(is_sat[tgt[ok]], 2, 1)
        due = (state == 2) & (t_evt <= k)
        if due.any():
            ti = np.where(due, tgt, 0)
            acc_fail = due & (inst[ar, ti] < QOUT)
            M["hof"] += acc_fail
            M["e_sig"] += due * np.where(is_sat[ti], EN["ho_sat"], EN["ho_ter"])
            state[acc_fail] = 3; t_evt[acc_fail] = k + 10
            ok = due & ~acc_fail
            if ok.any():
                fr, to = serv[ok], ti[ok]
                M["ho"][ok] += 1
                M["ho_sat2ter"][ok] += is_sat[fr] & ~is_sat[to]
                M["ho_ter2sat"][ok] += ~is_sat[fr] & is_sat[to]
                M["ho_sat2sat"][ok] += is_sat[fr] & is_sat[to]
                M["ho_ter2ter"][ok] += ~is_sat[fr] & ~is_sat[to]
                M["pp"][ok] += (to == prev_serv[ok]) & ((k * DT - last_ho[ok]) <= TPP)
                prev_serv[ok] = fr; serv[ok] = to; last_ho[ok] = k * DT
                state[ok] = 0; prep[ok] = False; ttt[ok] = 0; t310[ok] = 0
        due = (state == 3) & (t_evt <= k)
        if due.any():
            q = np.where(el, inst, -99.0)
            best = q.argmax(1)
            okr = due & (q.max(1) >= QOUT)
            extra = okr & is_sat[best] & (t_evt == k) & (tgt != -2)
            # satellite re-establishment needs one extra second (TA / Doppler acquisition)
            t_evt[extra] = k + 10; tgt[extra] = -2
            fin = okr & ~extra
            M["e_sig"] += fin * EN["reest"]
            prev_serv[fin] = serv[fin]; serv[fin] = best[fin]; last_ho[fin] = k * DT
            state[fin] = 0; prep[fin] = False; ttt[fin] = 0; tgt[fin] = -1

        # ---------------- triggers (connected users, not blocked)
        conn = state == 0
        Fs = F[ar, serv]
        if kind in ("A3", "CHO", "CR", "ML", "KF"):
            if kind == "KF":
                fc = kl + pol.get("hzn", 1.0) * np.clip(ks, -3, 3)
                cond = el & (fc > fc[ar, serv][:, None] + pol["off"]) & (F > Fs[:, None])
            else:
                off = pol.get("off", 3.0)
                cond = el & (F > Fs[:, None] + off)
            cond[ar, serv] = False
            ttt = np.where(cond, ttt + DT, 0.0)
            if pol.get("reset_ttt", True):
                ttt[block] = 0.0          # a certified stay suspends the execution condition
            ttt_need = pol.get("ttt", 0.32)
            fire = (ttt >= ttt_need - 1e-9)
            cho_like = kind in ("CHO", "ML") or (kind == "CR" and pol.get("fallback", "CHO") == "CHO")
            if cho_like:
                # CHO preparation (early condition, offset 0 dB), max 2 prepared targets
                pc = el & (F > Fs[:, None] + 0.0) & ~prep
                pc[ar, serv] = False
                pc &= conn[:, None] & (s_inst >= QOUT)[:, None]
                room = 2 - prep.sum(1)
                rank = np.cumsum(pc, 1)
                pc &= rank <= room[:, None]
                if pc.any():
                    prep |= pc
                    M["e_sig"] += pc.sum(1) * EN["prep"] + pc.any(1) * np.where(is_sat[serv], EN["mr_sat"], EN["mr_ter"])
                prep &= ~(F < Fs[:, None] - 3.0) & el
            anyf = fire.any(1) & conn & ~block
            if anyf.any():
                target = np.where(fire, F, -99).argmax(1)
                cmd = ~prep[ar, target] if cho_like else np.ones(U, bool)
                start_ho(anyf, target, cmd)
    # ---- aggregate
    hours = cfg.T / 3600.0
    out = {}
    for kk in ["ho", "ho_sat2ter", "ho_ter2sat", "ho_sat2sat", "ho_ter2ter", "pp", "hof", "rlf",
               "outage", "lowsinr", "e_meas", "e_sig", "e_ul", "proactive", "blocked", "relax_t"]:
        out[kk] = M[kk] / hours
    out["se"] = M["se"] / cfg.T
    out["energy"] = out["e_meas"] + out["e_sig"] + out["e_ul"]
    # closed-loop selective risks and relaxation miss rate
    # imminence: a HO will be *needed* within 30 s, i.e. the serving link is about to fail
    z = np.zeros_like(y_track)
    nz = must_track.astype(int)
    cs = np.concatenate([np.zeros((U, 1), int), np.cumsum(nz, 1)], 1)
    for e in range(E):
        z[:, e] = (cs[:, min(E, e + 31)] - cs[:, e]) > 0
    if dec["relax"]:
        R = np.stack(dec["relax"], 1)                    # (U, E-W+1)
        zz = z[:, W - 1:W - 1 + R.shape[1]]
        out["relax_miss"] = float((R & (zz == 1)).sum() / max(1, (zz == 1).sum()))
        out["relax_frac"] = float(R.mean())
    if dec["ho_sel"] and sum(dec["ho_sel"]) > 0:
        out["risk_ho"] = float(sum(dec["ho_err"]) / sum(dec["ho_sel"]))
        out["n_ho_sel"] = int(sum(dec["ho_sel"]))
    if dec["st_sel"] and sum(dec["st_sel"]) > 0:
        out["risk_st"] = float(sum(dec["st_err"]) / sum(dec["st_sel"]))
        out["n_st_sel"] = int(sum(dec["st_sel"]))
    out["per_user"] = {kk: v.tolist() for kk, v in out.items() if isinstance(v, np.ndarray)}
    res = {kk: (float(np.mean(v)) if isinstance(v, np.ndarray) else v) for kk, v in out.items() if kk != "per_user"}
    res["per_user"] = out["per_user"]
    res["sea"] = sea.tolist()
    if log:
        lg = {kk: np.stack(v, 1) for kk, v in lg.items()}
        lg["z"] = z
        return res, lg
    return res


def build_features(d, k, F, Fr, cand, valid, serv, relax, gnss_err=None):
    cfg = d["cfg"]; G = d["G"]; U = cand.shape[0]
    ar = np.arange(U)
    f = np.zeros((U, NC, NF), np.float32)
    Fs = F[ar, serv]
    for j in range(NC):
        c = cand[:, j]; v = valid[:, j]
        sat = c >= G
        si = np.clip(c - G, 0, d["S"] - 1); gi = np.clip(c, 0, G - 1)
        elev = d["elev"][ar, k, si]; rate = d["rate"][ar, k, si]
        dop = d["dopp"][ar, k, si]; tca = d["tca"][ar, k, si]
        dist = d["dist_g"][ar, k, gi]
        if gnss_err is not None:
            elev = elev + gnss_err["el"][:, k // EPOCH]; tca = tca + gnss_err["tca"][:, k // EPOCH]
            dop = dop * (1 + gnss_err["dop"][:, k // EPOCH]); dist = np.abs(dist + gnss_err["dist"][:, k // EPOCH])
        kmh = d["dist_g"][ar, min(k + 1, d["n"] - 1), gi] - d["dist_g"][ar, max(k - 1, 0), gi]
        f[:, j, 0] = np.where(j == 0, Fs / 10.0, (F[ar, c] - Fs) / 10.0)
        f[:, j, 1] = (Fr[ar, c] + 110.0) / 20.0
        f[:, j, 2] = np.where(sat, dop / 48e3, 0)
        f[:, j, 3] = np.where(sat, elev / 90.0, 0)
        f[:, j, 4] = np.where(sat, rate / 0.5, kmh / (2 * DT) * 1e3 / 20.0)
        f[:, j, 5] = np.where(sat, np.clip(tca / 300.0, -2, 2), np.minimum(dist / 50.0, 2))
        f[:, j, 6] = np.where(sat, 0.5, d["load"][k, gi])
        f[:, j, 7] = sat
        f[:, j, 8] = 1.0
        f[:, j] *= v[:, None]
    sp = d["users"]["speed"] * 1000 / 20.0
    dl = d["delay"][ar, k, serv] / 10.0
    g = np.stack([sp, dl, relax.astype(np.float32)], 1)
    return np.concatenate([f.reshape(U, -1), g], 1).astype(np.float32)
