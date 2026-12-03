"""Fig. 1 (system model: top view + side view) and Fig. 2 (CR-LEO framework)."""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Arc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from crleo.scenario import Cfg, make_topology, make_users, coast_y, sat_geometry, RE

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "figs"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6})
INK = "#222222"; SEA = "#dbe9f4"; LAND = "#efe6d2"; C_SAT = "#2b6cb0"; C_GNB = "#b7472a"; C_UE = "#2f855a"


def fig1():
    cfg = Cfg(n_users=12, T=300.0)
    rng = np.random.default_rng(5)
    topo = make_topology(cfg, rng); users = make_users(cfg, rng)
    fig = plt.figure(figsize=(7.1, 3.0))
    ax = fig.add_axes([0.05, 0.13, 0.52, 0.8])
    x = np.linspace(0, cfg.region_x, 400); cy = coast_y(cfg, x)
    ax.fill_between(x, cy, 75, color=SEA, lw=0); ax.fill_between(x, -30, cy, color=LAND, lw=0)
    ax.plot(x, cy, color="#7a8a99", lw=0.8)
    g = topo["gnb"]
    ax.scatter(g[:, 0], g[:, 1], marker="^", s=22, color=C_GNB, zorder=3, label="Terrestrial gNB")
    for gx, gy, gh in g[g[:, 2] > 40]:
        ax.add_patch(Circle((gx, gy), 36.8 if False else 30, fill=False, lw=0.3, ls=":", color=C_GNB, alpha=0.6))
    for u in range(cfg.n_users):
        p = users["pos"][u]
        ax.plot(p[:, 0], p[:, 1], color=C_UE, lw=0.9)
        ax.scatter(p[-1, 0], p[-1, 1], s=8, color=C_UE, zorder=4)
    hd = np.deg2rad(cfg.track_heading)
    for k in range(-1, 2):
        c = k * 60.0 + 20
        xs = np.array([-200, 400]); px = xs * np.cos(hd) - c * np.sin(hd); py = xs * np.sin(hd) + c * np.cos(hd)
        ax.plot(px, py, color=C_SAT, lw=0.7, ls="--")
    ax.annotate("", xy=(150, 62), xytext=(132, 31), arrowprops=dict(arrowstyle="->", color=C_SAT, lw=0.9))
    ax.text(118, 66, "LEO ground tracks\n(≈6.9 km/s)", color=C_SAT, fontsize=7)
    ax.plot([], [], color=C_UE, lw=0.9, label="UE trajectories (vessels / vehicles)")
    ax.plot([], [], color=C_SAT, lw=0.7, ls="--", label="LEO sub-satellite tracks")
    ax.text(6, 70, "Sea (two-ray, σ = 4 dB)", fontsize=7, color="#3a5a78")
    ax.text(6, -27, "Land (RMa NLOS, σ = 8 dB; satellite LOS/NLOS)", fontsize=7, color="#6b5a33")
    ax.set_xlim(0, cfg.region_x); ax.set_ylim(-30, 75)
    ax.set_xlabel("x [km]"); ax.set_ylabel("y [km]")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=6.3, frameon=True, framealpha=0.9)
    ax.set_title("(a) Top view of the LEO–terrestrial sandbox", fontsize=8.5)
    # side view
    ax2 = fig.add_axes([0.63, 0.13, 0.35, 0.8])
    th = np.linspace(-0.16, 0.16, 200)
    ax2.plot(RE * np.sin(th), RE * np.cos(th) - RE, color="#7a8a99", lw=1)
    rs = RE + cfg.h_sat
    ax2.plot(rs * np.sin(th), rs * np.cos(th) - RE, color=C_SAT, lw=0.6, ls="--")
    ue = (0.0, 0.0)
    for a, lab in [(-0.06, "$s_1$ (setting)"), (0.025, "$s_2$ (rising)")]:
        sx, sy = rs * np.sin(a), rs * np.cos(a) - RE
        ax2.plot([ue[0], sx], [ue[1], sy], color=C_SAT, lw=0.8)
        ax2.scatter(sx, sy, s=28, marker="s", color=C_SAT, zorder=3)
        ax2.text(sx - 60, sy + 40, lab, fontsize=7, color=C_SAT)
    ax2.scatter(*ue, s=18, color=C_UE, zorder=4); ax2.text(10, -60, "UE", fontsize=7, color=C_UE)
    ax2.plot([0, 300], [0, 0], color=INK, lw=0.4)
    ax2.add_patch(Arc(ue, 260, 260, theta1=0, theta2=np.rad2deg(np.arctan2(rs * np.cos(0.025) - RE, rs * np.sin(0.025))),
                      color=INK, lw=0.6))
    ax2.text(140, 25, r"$\varepsilon_{s}(t)$", fontsize=8)
    ax2.text(-330, 300, r"$d_s(t)$, $\tau_s=d_s/c$", fontsize=7.5, rotation=0)
    ax2.text(-380, 700, r"$h_{\rm sat}=600$ km", fontsize=7, color=C_SAT)
    ax2.scatter([-60], [0.05], marker="^", s=25, color=C_GNB, zorder=4); ax2.text(-120, -60, "gNB", fontsize=7, color=C_GNB)
    ax2.text(-400, 560, r"$f_D=-\dot d_s f_c/c$", fontsize=7.5)
    ax2.set_xlim(-450, 450); ax2.set_ylim(-100, 860); ax2.set_aspect("equal"); ax2.axis("off")
    ax2.set_title("(b) Side view: elevation, slant range, Doppler", fontsize=8.5)
    fig.savefig(os.path.join(OUT, "fig1_system.pdf")); fig.savefig(os.path.join(OUT, "fig1_system.png"), dpi=220)


def box(ax, x, y, w, h, txt, fc, fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec=INK, lw=0.6))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arr(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK, **kw))


def fig2():
    fig = plt.figure(figsize=(7.1, 3.1)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    c1, c2, c3, c4 = "#e8eef6", "#eef5ea", "#fbefe3", "#f3e8f3"
    box(ax, 0.01, 0.62, 0.17, 0.3, "UE measurements\nL3-filtered RSRP / SINR\n(Tm or κTm)\n+ ephemeris geometry\n(elev., Doppler, TCA)", c1)
    box(ax, 0.01, 0.2, 0.17, 0.3, "Rank-based candidate\nlist $\\mathcal{C}_t$ = (serving,\n$n_1,n_2,n_3$) and window\n$\\mathbf{X}_t\\in\\mathbb{R}^{16\\times 39}$", c1)
    box(ax, 0.23, 0.2, 0.19, 0.72, "Two-head temporal\nattention predictor\n\nembedding $d=32$\nquery = latest epoch\n\nHead 1: next serving\nrank $\\hat{p}_t(k)$\nHead 2: imminence\n$q_t=P(z_t=1)$\n\n7.1 k params", c2)
    box(ax, 0.47, 0.62, 0.2, 0.3, "Temperature scaling\n(split A)\n+ on-policy LTT with\nuser-clustered p-values\n→ $\\lambda_{HO},\\lambda_{st}$", c3)
    box(ax, 0.47, 0.2, 0.2, 0.3, "Mondrian conformal\non positives ($z=1$)\n→ $\\tau_r$ with\n$P(q<\\tau_r\\mid z=1)\\leq\\delta_r$", c3)
    box(ax, 0.72, 0.2, 0.27, 0.72, "", c4)
    ax.text(0.855, 0.875, "Risk-controlled decision rule", ha="center", fontsize=7.6, weight="bold")
    rules = ["1) $\\max_k \\hat p_t(k)\\geq\\lambda_{HO}$ → proactive HO",
             "2) $\\hat p_t(0)\\geq\\lambda_{st}$ & guard → certified stay\n    (block CHO execution, reset TTT)",
             "3) otherwise → standard CHO\n    (3 dB / 320 ms, ≤2 prepared)",
             "4) $q_t<\\tau_r$ & serving lead > 3 dB\n    → relax neighbours to $\\kappa T_m$"]
    for i, r in enumerate(rules):
        ax.text(0.735, 0.77 - i * 0.145, r, fontsize=6.9, va="top")
    arr(ax, (0.095, 0.62), (0.095, 0.5)); arr(ax, (0.18, 0.35), (0.23, 0.45)); arr(ax, (0.42, 0.7), (0.47, 0.77))
    arr(ax, (0.42, 0.4), (0.47, 0.35)); arr(ax, (0.67, 0.77), (0.72, 0.7)); arr(ax, (0.67, 0.35), (0.72, 0.4))
    ax.add_patch(FancyArrowPatch((0.86, 0.19), (0.09, 0.19), connectionstyle="arc3,rad=-0.12", arrowstyle="-|>",
                                 mutation_scale=7, lw=0.6, color="#555555", ls="--"))
    ax.text(0.47, 0.02, "closed loop: decisions change serving node, measurement rate and therefore future inputs (on-policy calibration)",
            ha="center", fontsize=6.8, color="#444444")
    fig.savefig(os.path.join(OUT, "fig2_framework.pdf")); fig.savefig(os.path.join(OUT, "fig2_framework.png"), dpi=220)


if __name__ == "__main__":
    fig1(); fig2(); print("ok")
