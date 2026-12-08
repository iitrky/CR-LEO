"""Generate LaTeX tables (Table 2-4) and a numbers file directly from results JSON."""
import os, json
R = os.path.join(os.path.dirname(__file__), "..", "results")
P = os.path.join(os.path.dirname(__file__), "..", "paper", "generated"); os.makedirs(P, exist_ok=True)


def f(v, nd=1):
    return "--" if v is None else f"{v:.{nd}f}"


def pm(row, k, nd=1):
    return f"{row[k]:.{nd}f}$\\pm${row[k + '_ci']:.{nd}f}"


def table2():
    S = json.load(open(os.path.join(R, "main.json")))
    order = ["A3-Std", "A3-Robust", "CHO", "CHO-Robust", "LEO-only", "Terrestrial-only", "KF-PHO", "DNN-PHO",
             "HGB-PHO", "CR-LEO w/o risk control", "CR-LEO", "CR-LEO+ (CHO-Robust fallback)"]
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Main results on 160 test users (4 episodes, 53.3 user-hours). Mean $\pm$ 95\% confidence half-width across users. Energy in J/h per UE (measurement / signalling / uplink). Selective risks are measured in closed loop; ``--'' means the rule is not used or was never certified.}\label{tab:main}",
         r"\scriptsize", r"\setlength{\tabcolsep}{2.4pt}",
         r"\resizebox{\linewidth}{!}{\begin{tabular}{lccccccccccc}", r"\toprule",
         r"Scheme & HO/h & Ping-pong & HOF/h & RLF/h & Outage & SINR$<$-3\,dB & SE & Energy & $E^{\mathrm{meas}}/E^{\mathrm{sig}}/E^{\mathrm{ul}}$ & $\hat R_{\mathrm{st}}$ & Relax miss\\",
         r" & & [\%] & & & [s/h] & [s/h] & [b/s/Hz] & [J/h] & [J/h] & & \\", r"\midrule"]
    for n in order:
        if n not in S: continue
        r = S[n]; nm = n.replace("CR-LEO+ (CHO-Robust fallback)", "CR-LEO+ (robust fallback)")
        if n.startswith("CR-LEO") and "w/o" not in n: nm = r"\textbf{" + nm + "}"
        L.append(f"{nm} & {pm(r,'ho')} & {r['pp_pct']:.1f} & {pm(r,'hof',2)} & {pm(r,'rlf',2)} & {pm(r,'outage')} & "
                 f"{r['lowsinr']:.1f} & {r['se']:.2f} & {pm(r,'energy')} & {r['e_meas']:.1f}/{r['e_sig']:.1f}/{r['e_ul']:.1f} & "
                 f"{f(r.get('risk_st'),3)} & {f(r.get('relax_miss') if r.get('relax_frac', 0) > 0 else None,3)}\\\\")
        if n in ("CHO-Robust", "Terrestrial-only", "HGB-PHO"): L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    open(os.path.join(P, "table2.tex"), "w").write("\n".join(L))


def table3():
    S = json.load(open(os.path.join(R, "ablation.json")))
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Ablation and risk-budget sensitivity (test episodes 300--303, 160 users, the same set as Table~\\ref{tab:main}). $\Delta$ is relative to CHO.}\label{tab:ablation}",
         r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
         r"\begin{tabular}{lccccccc}", r"\toprule",
         r"Variant & HO/h & HOF/h & Outage & Energy & $\Delta$HO & $\Delta E$ & $\hat R_{\mathrm{st}}$ / miss\\", r"\midrule"]
    for n, r in S.items():
        dho = "--" if n == "CHO" else f"{r['ho_delta_pct']:+.1f}\\%"
        de = "--" if n == "CHO" else f"{r['energy_delta_pct']:+.1f}\\%"
        rk = f"{f(r.get('risk_st'),3)} / {f(r.get('relax_miss'),3)}"
        nm = n.replace("a_st", r"$\alpha_{\mathrm{st}}$").replace("a_HO", r"$\alpha_{\mathrm{HO}}$").replace("λ", r"$\lambda$")
        L.append(f"{nm} & {r['ho']:.1f} & {r['hof']:.2f} & {r['outage']:.1f} & {r['energy']:.1f} & {dho} & {de} & {rk}\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(P, "table3.tex"), "w").write("\n".join(L))


def table4():
    S = json.load(open(os.path.join(R, "ood.json")))
    pols = ["CHO", "CHO-Robust", "DNN-PHO", "CR-LEO w/o risk control", "CR-LEO", "CR-LEO+ (CHO-Robust fallback)"]
    short = {"CHO": "CHO", "CHO-Robust": "CHO-Rob", "DNN-PHO": "DNN-PHO", "CR-LEO w/o risk control": "w/o RC",
             "CR-LEO": "CR-LEO", "CR-LEO+ (CHO-Robust fallback)": "CR-LEO+"}
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Robustness and OOD analysis (episodes 400--401, 80 users per condition; thresholds calibrated in-distribution and not re-tuned). Each cell: HO/h, HOF/h, outage [s/h], energy [J/h]; last column: closed-loop stay risk and relaxation miss rate of CR-LEO.}\label{tab:ood}",
         r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
         r"\resizebox{\linewidth}{!}{\begin{tabular}{l" + "c" * len(pols) + "c}", r"\toprule",
         "Condition & " + " & ".join(short[p] for p in pols) + r" & CR-LEO $\hat R_{\mathrm{st}}$ / miss\\", r"\midrule"]
    for cond, rows in S.items():
        cells = []
        for p in pols:
            r = rows.get(p)
            cells.append("--" if r is None else f"{r['ho']:.0f}/{r['hof']:.2f}/{r['outage']:.0f}/{r['energy']:.0f}")
        c = rows.get("CR-LEO", {})
        L.append(f"{cond} & " + " & ".join(cells) + f" & {f(c.get('risk_st'),3)} / {f(c.get('relax_miss'),3)}\\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    open(os.path.join(P, "table4.tex"), "w").write("\n".join(L))


if __name__ == "__main__":
    for fn in (table2, table3, table4):
        try:
            fn(); print("ok", fn.__name__)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)


def table_energy():
    rows = json.load(open(os.path.join(R, "energy_sensitivity.json")))
    keys = ["CR-LEO vs CHO", "CR-LEO+ (CHO-Robust fallback) vs CHO-Robust", "CR-LEO+ (CHO-Robust fallback) vs CHO"]
    pick = [(1, 1, 1), (0.5, 1, 1), (2, 1, 1), (1, 0.5, 1), (1, 2, 1), (1, 1, 0.5), (1, 1, 2), (0.5, 0.5, 2), (2, 2, 0.5)]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Sensitivity of the energy change to the assumed per-event costs (test episodes 300--303). Each part of \eqref{eq:energy} is scaled by the factor shown. Range over all 27 combinations of $\{0.5,1,2\}^3$ in the last row.}\label{tab:esens}",
         r"\footnotesize", r"\begin{tabular}{cccccc}", r"\toprule",
         r"$E^{\mathrm{meas}}$ & $E^{\mathrm{sig}}$ & $E^{\mathrm{ul}}$ & CR-LEO vs CHO & CR-LEO+ vs CHO-Rob. & CR-LEO+ vs CHO\\", r"\midrule"]
    for r in rows:
        if (r["meas"], r["sig"], r["ul"]) in pick:
            L.append(f"$\\times${r['meas']:g} & $\\times${r['sig']:g} & $\\times${r['ul']:g} & " + " & ".join(f"{r[k]:+.1f}\\%" for k in keys) + r"\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{3}{c}{range (27 cases)} & " + " & ".join(
        f"{min(r[k] for r in rows):+.1f} to {max(r[k] for r in rows):+.1f}\\%" for k in keys) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(P, "table_energy.tex"), "w").write("\n".join(L))


def table_audit():
    M = json.load(open(os.path.join(R, "main.json")))
    A = json.load(open(os.path.join(R, "ablation.json")))
    O = json.load(open(os.path.join(R, "ood.json")))
    def row(setting, eps, r, st_b=0.02, rx_b=0.05):
        rs, rm = r.get("risk_st"), r.get("relax_miss")
        ok = lambda v, b: "--" if v is None else (f"{100*v:.2f}" + ("" if v <= b else r"$^{\dagger}$"))
        return f"{setting} & {eps} & {ok(rs, st_b)} & {100*st_b:.0f} & {ok(rm, rx_b)} & {100*rx_b:.0f}\\\\"
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Guarantee audit: closed-loop selective stay risk and relaxation miss rate [\%] against their budgets. $^{\dagger}$ marks a value above budget. The proactive-HO rule was never certified, so its risk is not applicable.}\label{tab:audit}",
         r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llcccc}", r"\toprule",
         r"Setting & Episodes & $\hat R_{\mathrm{st}}$ & budget & $\hat R_{\mathrm{rx}}$ & budget\\", r"\midrule",
         row("CR-LEO, in-distribution", "300--303", M["CR-LEO"]),
         row("CR-LEO+, in-distribution", "300--303", M["CR-LEO+ (CHO-Robust fallback)"])]
    for n in ["CR-LEO seed 1", "CR-LEO seed 2", "w/o temporal attention", "w/o ephemeris features", "w/o imminence head"]:
        if n in A: L.append(row(n, "300--303", A[n]))
    for n, (st, ho) in [("risk budget a_st=0.01, a_HO=0.1", (0.01, 0.1)), ("risk budget a_st=0.05, a_HO=0.1", (0.05, 0.1))]:
        if n in A: L.append(row(f"$\\alpha_{{\\mathrm{{st}}}}={st}$", "300--303", A[n], st_b=st))
    L.append(r"\midrule")
    for cond, rows in O.items():
        L.append(row(f"CR-LEO, {cond}", "400--401", rows["CR-LEO"]))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(P, "table_audit.tex"), "w").write("\n".join(L))


if __name__ == "__main__":
    for fn in (table_energy, table_audit):
        try:
            fn(); print("ok", fn.__name__)
        except (FileNotFoundError, KeyError) as e:
            print("skip", fn.__name__, e)
