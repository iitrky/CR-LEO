"""Fig. 3 (failures vs energy, sea/land split, energy split) and Fig. 4 (selective risk vs threshold)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "figs")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})
BASE = "#8a8f98"; CR = "#1f5fa8"; NR = "#d08a2e"; ML = "#6a9a5b"
COL = {"CR-LEO": CR, "CR-LEO w/o risk control": NR, "DNN-PHO": ML, "HGB-PHO": ML, "KF-PHO": "#9b6bb3"}


def fig3():
    S = json.load(open(os.path.join(R, "main.json")))
    names = list(S.keys())
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5), gridspec_kw=dict(wspace=0.42, width_ratios=[1.15, 1, 1.15]))
    a = ax[0]
    for n in names:
        if n == "Terrestrial-only":
            continue
        x = S[n]["energy"]; y = S[n]["hof"] + S[n]["rlf"]
        a.errorbar(x, y, xerr=S[n]["energy_ci"], yerr=np.hypot(S[n]["hof_ci"], S[n]["rlf_ci"]), fmt="o",
                   ms=4, color=COL.get(n, BASE), elinewidth=0.6, capsize=1.5)
        off = {"CHO": (-22, -12), "CHO-Robust": (-20, 9), "CR-LEO+ (CHO-Robust fallback)": (-30, 7), "CR-LEO": (-16, -13),
               "DNN-PHO": (8, -13), "HGB-PHO": (5, 2), "CR-LEO w/o risk control": (4, 4)}.get(n, (3, 2))
        lab = {"CR-LEO w/o risk control": "w/o RC", "CR-LEO+ (CHO-Robust fallback)": "CR-LEO+"}.get(n, n)
        a.annotate(lab, (x, y), fontsize=5.8, xytext=off, textcoords="offset points")
    a.set_xlabel("UE radio energy [J/h]"); a.set_ylabel("HOF + RLF [1/h]")
    a.set_title("(a) failures vs energy", fontsize=8)
    b = ax[1]
    show = ["A3-Std", "CHO", "DNN-PHO", "CR-LEO w/o risk control", "CR-LEO"]
    xs = np.arange(len(show)); w = 0.38
    b.bar(xs - w / 2, [S[n]["outage_sea"] for n in show], w, color="#7fa7cf", label="sea UEs")
    b.bar(xs + w / 2, [S[n]["outage_land"] for n in show], w, color="#c9a86a", label="land UEs")
    b.set_xticks(xs); b.set_xticklabels(["A3", "CHO", "DNN", "w/o RC", "CR-LEO"], fontsize=6.2, rotation=30)
    b.set_ylabel("outage [s/h]"); b.legend(fontsize=6, frameon=False); b.set_title("(b) outage by medium", fontsize=8)
    c = ax[2]
    show = ["A3-Std", "A3-Robust", "CHO", "KF-PHO", "DNN-PHO", "HGB-PHO", "CR-LEO"]
    xs = np.arange(len(show)); bot = np.zeros(len(show))
    for k, col, lab in [("e_meas", "#4c78a8", "measurement"), ("e_sig", "#f58518", "signalling"), ("e_ul", "#54a24b", "uplink")]:
        v = np.array([S[n][k] for n in show]); c.bar(xs, v, 0.65, bottom=bot, color=col, label=lab); bot += v
    c.set_xticks(xs); c.set_xticklabels(["A3", "A3-R", "CHO", "KF", "DNN", "HGB", "CR"], fontsize=6.5)
    c.set_ylabel("energy [J/h]"); c.set_ylim(0, 118); c.legend(fontsize=5.6, frameon=False, loc="upper center", ncol=3, handlelength=1, columnspacing=0.6)
    c.set_title("(c) energy split", fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.88)
    fig.savefig(os.path.join(OUT, "fig3_failures_energy.pdf")); fig.savefig(os.path.join(OUT, "fig3_failures_energy.png"), dpi=220)


def fig4():
    C = json.load(open(os.path.join(R, "curves.json")))
    T = json.load(open(os.path.join(R, "calibration.json")))
    lam = np.array(C["lam"])
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4), gridspec_kw=dict(wspace=0.45))
    for a, key, alpha, lt, title in [(ax[0], "st", 0.02, T["lam_st"], "(a) certified stay"),
                                     (ax[1], "ho", 0.10, T["lam_ho"], "(b) proactive HO")]:
        r = np.array([np.nan if v is None else v for v in C[f"{key}_risk"]]); cov = np.array(C[f"{key}_cov"])
        a.plot(lam, r, color=CR, lw=1.2, label="selective error (test)")
        a.axhline(alpha, color="#b03a2e", ls="--", lw=0.8, label=fr"budget $\alpha$={alpha}")
        if lt is not None:
            a.axvline(lt, color="#333333", ls=":", lw=0.8, label=fr"on-policy $\lambda$={lt:.3f}")
        if key == "st" and T.get("offpolicy", {}).get("lam_st") is not None:
            a.axvline(T["offpolicy"]["lam_st"], color="#999999", ls=":", lw=0.8, label=fr"i.i.d. LTT $\lambda$={T['offpolicy']['lam_st']:.3f}")
        a.set_xlabel(r"threshold $\lambda$"); a.set_ylabel("selective error")
        a2 = a.twinx(); a2.plot(lam, cov, color="#7a7a7a", lw=0.9); a2.set_ylabel("coverage", color="#7a7a7a")
        a2.spines["top"].set_visible(False)
        a.set_title(title, fontsize=8); a.legend(fontsize=5.8, frameon=False, loc="upper left" if key == "ho" else "upper right")
    fig.subplots_adjust(left=0.09, right=0.92, bottom=0.18, top=0.88)
    fig.savefig(os.path.join(OUT, "fig4_calibration.pdf")); fig.savefig(os.path.join(OUT, "fig4_calibration.png"), dpi=220)


if __name__ == "__main__":
    fig3(); fig4(); print("ok")
