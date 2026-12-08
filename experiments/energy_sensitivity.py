"""Sensitivity of the energy gain to the assumed per-event costs.
Each energy part is linear in its own cost parameters, so scaling a part's
costs by s scales that part by s exactly (counts do not depend on the costs)."""
import os, json, itertools
R = os.path.join(os.path.dirname(__file__), "..", "results")
S = json.load(open(os.path.join(R, "main.json")))
pairs = [("CR-LEO", "CHO"), ("CR-LEO+ (CHO-Robust fallback)", "CHO-Robust"), ("CR-LEO+ (CHO-Robust fallback)", "CHO")]
rows = []
for sm, ss, su in itertools.product([0.5, 1, 2], repeat=3):
    tot = {n: sm * S[n]["e_meas"] + ss * S[n]["e_sig"] + su * S[n]["e_ul"] for n in S}
    rows.append(dict(meas=sm, sig=ss, ul=su, **{f"{a} vs {b}": 100 * (tot[a] - tot[b]) / tot[b] for a, b in pairs}))
json.dump(rows, open(os.path.join(R, "energy_sensitivity.json"), "w"), indent=1)
for r in rows:
    print(r["meas"], r["sig"], r["ul"], *[f"{r[k]:+.1f}" for k in r if " vs " in k])
