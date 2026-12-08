"""Quick demo (about 30 s on a laptop): one small episode, CHO versus CR-LEO with the shipped model.

    python scripts/quick_demo.py
"""
import os, sys, json, pickle
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from crleo.scenario import Cfg, generate
from crleo import sim

th = json.load(open(os.path.join(ROOT, "results", "calibration.json")))
model = pickle.load(open(os.path.join(ROOT, "results", "models", "model_crleo.pkl"), "rb"))
d = generate(Cfg(n_users=10, T=600.0), seed=300)
m10, mn3 = sim.oracle_tables(d)
cr = dict(kind="CR", lam_ho=th["lam_ho"] if th["lam_ho"] is not None else 2.0, lam_st=th["lam_st"], tau_r=th["tau_r"])
print(f"thresholds: lambda_HO={th['lam_ho']}  lambda_st={th['lam_st']:.3f}  tau_r={th['tau_r']:.3f}")
print(f"{'scheme':8s} {'HO/h':>7s} {'HOF/h':>6s} {'outage s/h':>10s} {'energy J/h':>10s} {'stay risk':>9s} {'relax miss':>10s}")
for name, pol, mdl in [("CHO", dict(kind="CHO"), None), ("CR-LEO", cr, model)]:
    r = sim.run(d, pol, seed=300, model=mdl, m10=m10, mn3=mn3)
    print(f"{name:8s} {r['ho']:7.1f} {r['hof']:6.2f} {r['outage']:10.1f} {r['energy']:10.1f} "
          f"{r.get('risk_st', float('nan')):9.3f} {r.get('relax_miss', float('nan')):10.3f}")
print("(10 users x 10 min: numbers are noisy; the paper uses 160 users x 20 min)")
