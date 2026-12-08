import json, os, pickle
import numpy as np
from crleo.scenario import Cfg, generate
from crleo import sim

ROOT = os.path.join(os.path.dirname(__file__), "..")


def small():
    d = generate(Cfg(n_users=4, T=120.0), seed=7)
    return d, *sim.oracle_tables(d)


def test_channel_shapes_and_ranges():
    d, m10, mn3 = small()
    assert d["sinr"].shape == (4, 1200, d["N"])
    assert d["elev"].max() <= 90.0 and np.isfinite(d["sinr"]).all()


def test_all_rule_based_policies_run_and_are_deterministic():
    d, m10, mn3 = small()
    for pol in [dict(kind="A3", off=3.0, ttt=0.32), dict(kind="CHO"), dict(kind="CHO", layer="sat"),
                dict(kind="CHO", layer="ter"), dict(kind="KF", off=3.0, ttt=0.32)]:
        r1 = sim.run(d, pol, seed=1, m10=m10, mn3=mn3)
        r2 = sim.run(d, pol, seed=1, m10=m10, mn3=mn3)
        assert r1["ho"] == r2["ho"] and r1["energy"] > 0
        assert abs(r1["energy"] - (r1["e_meas"] + r1["e_sig"] + r1["e_ul"])) < 1e-6


def test_crleo_policy_with_shipped_model():
    d, m10, mn3 = small()
    th = json.load(open(os.path.join(ROOT, "results", "calibration.json")))
    model = pickle.load(open(os.path.join(ROOT, "results", "models", "model_crleo.pkl"), "rb"))
    pol = dict(kind="CR", lam_ho=2.0, lam_st=th["lam_st"], tau_r=th["tau_r"])
    r = sim.run(d, pol, seed=1, model=model, m10=m10, mn3=mn3)
    assert r["blocked"] > 0 and 0 <= r.get("relax_frac", 0) <= 1
