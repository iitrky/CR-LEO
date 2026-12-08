[![tests](https://github.com/iitrky/CR-LEO/actions/workflows/tests.yml/badge.svg)](https://github.com/iitrky/CR-LEO/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24973562.svg)](https://doi.org/10.5281/zenodo.24973562)

# CR-LEO — Calibrated Risk Control for Energy-Efficient Handover in Integrated LEO Satellite and Terrestrial Networks

Reference implementation of the paper

> A. Julian, R. Devi R, and G. A. Dalton, "Calibrated Risk Control for Energy Efficient Handover in Integrated
> LEO Satellite and Terrestrial Networks," submitted to *IEEE Transactions on Vehicular Technology*, 2026.

CR-LEO is a **safety wrapper around 3GPP conditional handover (CHO)**. A small two-head temporal-attention
predictor proposes *stay* and *handover* decisions; a Learn-then-Test (LTT) layer releases them only when a
selective-error budget is met, a Mondrian conformal threshold decides when neighbour measurements may be
relaxed, and every other decision epoch runs standard CHO. Because handover data are dependent and
policy-driven, the thresholds are re-tested **on-policy with user-clustered p-values**; the resulting risk
control is asymptotic, and every experiment audits it.

Everything runs on a CPU with NumPy, SciPy, scikit-learn and Matplotlib. The attention network is written
in plain NumPy with manual back-propagation and a finite-difference gradient check; no deep-learning
framework or GPU is required.

---

## Contents

```
CR-LEO/
├── crleo/                    library
│   ├── scenario.py           LEO ephemeris, elevation, slant range, Doppler, TCA; satellite + terrestrial channel; SINR
│   ├── sim.py                closed-loop handover engine, policies, oracle labels, metrics, energy model
│   ├── model.py              two-head temporal attention network (7,109 parameters), Adam, temperature scaling
│   ├── calib.py              Learn-then-Test (binomial and user-clustered), Mondrian conformal threshold
│   └── data.py               dataset construction from behaviour-policy logs, GNSS-loss feature errors
├── experiments/
│   ├── stage1_train.py       collect training data, train CR-LEO (3 seeds), ablation models, DNN/HGB baselines
│   ├── stage2_eval.py        calibration (off- and on-policy), main results, ablation, OOD, calibration curves
│   ├── energy_sensitivity.py exact re-weighting of the energy model (27 cost scalings)
│   ├── make_tables.py        LaTeX tables generated from results/*.json  -> paper/generated/
│   ├── fig_system.py         Fig. 1 (system model) and Fig. 2 (framework)
│   └── fig_results.py        Fig. 3 (failures vs energy) and Fig. 4 (selective risk vs threshold)
├── results/                  JSON results used in the paper + trained models (results/models/*.pkl)
├── paper/                    IEEE TVT LaTeX source (IEEEtran), figures, verified reference list
├── tests/                    unit and smoke tests (pytest)
├── scripts/                  quick_demo.py, run_all.sh
└── docs/IMPLEMENTATION.md    detailed implementation notes and equation-to-code map
```

## Installation

```bash
git clone https://github.com/iitrky/CR-LEO.git
cd CR-LEO
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
```

Tested with Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.9.1 and Matplotlib 3.11. The pickled DNN/HGB
baselines need the pinned scikit-learn version; everything else is version-tolerant.

## Quick start (about 30 s)

```bash
python scripts/quick_demo.py     # one small episode: CHO vs CR-LEO with the shipped model and thresholds
python -m pytest -q tests        # 9 tests: gradient check, LTT/Mondrian validity, simulator smoke tests
```

## Reproducing the paper

```bash
bash scripts/run_all.sh          # full pipeline, about 2-3 h on 2 CPU cores
```

or step by step:

| Step | Command | Output | Time (2 cores) |
|---|---|---|---|
| 1 | `python experiments/stage1_train.py` | `results/models/*.pkl`, `results/cal.npz`, `results/train_stats.json` | ~30 min |
| 2 | `python experiments/stage2_eval.py main` | `results/main.json`, `results/calibration.json` (Table IV) | ~15 min |
| 3 | `python experiments/stage2_eval.py abl` | `results/ablation.json` (Table VI) | ~45 min |
| 4 | `python experiments/stage2_eval.py ood` | `results/ood.json` (Table VII) | ~20 min |
| 5 | `python experiments/stage2_eval.py curves` | `results/curves.json` (Fig. 4) | ~10 min |
| 6 | `python experiments/energy_sensitivity.py` | `results/energy_sensitivity.json` (Table V) | seconds |
| 7 | `python experiments/make_tables.py; python experiments/fig_system.py; python experiments/fig_results.py` | tables and figures | seconds |

Step 1 skips models that already exist in `results/models/`; delete them to retrain. If `results/cal.npz`
(15 MB, not versioned) is missing, step 2 regenerates it from the fixed calibration seeds. Run the stages one
at a time on machines with less than 8 GB RAM.

**Seeds.** Training episodes 100–107 (320 users), calibration split A 200, on-policy calibration 201–204
(160 users), test 300–303 (160 users, 53.3 user-hours), OOD 400–401 (80 users per condition). All schemes see
identical channel realisations (common random numbers), so differences between schemes are paired.

## Main results (test episodes 300–303, 160 users, per-user means)

| Scheme | HO/h | Ping-pong % | HOF/h | RLF/h | Outage s/h | SE b/s/Hz | Energy J/h | Stay risk | Relax miss |
|---|---|---|---|---|---|---|---|---|---|
| A3-Std | 275.2 | 22.7 | 7.29 | 3.38 | 68.9 | 3.67 | 80.9 | – | – |
| A3-Robust | 95.9 | 5.1 | 6.83 | 4.76 | 52.4 | 3.51 | 74.9 | – | – |
| CHO | 281.3 | 22.7 | 2.25 | 3.43 | 62.2 | 3.69 | 89.0 | – | – |
| CHO-Robust | 101.7 | 5.2 | 1.26 | 4.76 | 44.7 | 3.52 | 81.2 | – | – |
| LEO-only | 70.0 | 29.5 | 2.98 | 10.33 | 78.3 | 2.72 | 71.9 | – | – |
| Terrestrial-only | 299.8 | 26.5 | 5.74 | 8.08 | 164.6 | 3.31 | 32.7 | – | – |
| KF-PHO | 312.3 | 16.4 | 10.26 | 3.51 | 81.3 | 3.62 | 83.5 | – | – |
| DNN-PHO | 299.3 | 25.9 | 2.40 | 3.51 | 68.0 | 3.69 | 90.3 | – | – |
| HGB-PHO | 333.8 | 34.4 | 3.13 | 3.54 | 74.6 | 3.68 | 92.1 | – | – |
| CR-LEO w/o risk control | 500.2 | 54.9 | 5.27 | 3.24 | 108.5 | 3.63 | 90.2 | 0.021 | 0.034 |
| CR-LEO | 242.4 | 20.9 | 1.74 | 3.67 | 56.7 | 3.67 | 76.3 | 0.020 | 0.048 |
| CR-LEO+ (CHO-Robust fallback) | 98.1 | 4.8 | 1.22 | 4.74 | 44.3 | 3.52 | 73.9 | 0.021 | 0.001 |

Against CHO, CR-LEO reduces handovers by 13.9 %, handover failures by 22.5 %, outage by 8.7 % and UE radio
energy by 14.3 % (paired Wilcoxon p ≤ 2·10⁻³). Most of the handover reduction available in this scenario comes
from hysteresis tuning (CHO-Robust); on top of CHO-Robust, CR-LEO+ adds about 9 % energy saving. The
proactive-handover branch was never certified by LTT, so it always falls back to CHO. The measured stay risk
was 2.0–2.5 % against a 2 % budget without distribution shift and up to 2.8 % with it (Table VIII of the
paper); the control is asymptotic, not finite-sample.

## Using CR-LEO in your own simulator

```python
import pickle, json
from crleo.scenario import Cfg, generate
from crleo import sim

d = generate(Cfg(n_users=40, T=1200.0), seed=300)        # or build the same dict from your own traces
th = json.load(open("results/calibration.json"))
model = pickle.load(open("results/models/model_crleo.pkl", "rb"))
policy = dict(kind="CR", lam_ho=th["lam_ho"] or 2.0, lam_st=th["lam_st"], tau_r=th["tau_r"])
res = sim.run(d, policy, seed=300, model=model)
print(res["ho"], res["hof"], res["outage"], res["energy"], res.get("risk_st"))
```

To evaluate on measured data, provide the arrays that `scenario.generate` returns (`sinr`, `rsrp`, `elig`,
`elev`, `rate`, `dopp`, `tca`, `dist_g`, `load`, `delay` on a 0.1 s grid); see `docs/IMPLEMENTATION.md`.

## Limitations

Simulation only (no measured LEO or maritime traces); assumed per-event energy costs (bounded by the
sensitivity analysis); asymptotic, user-clustered risk control; straight LEO ground tracks; no feeder-link
handover.

## Citation

Please cite the paper and the archived software if you use this code (see also `CITATION.cff`):

> A. Julian, R. Devi R, and G. A. Dalton, "CR-LEO: Calibrated risk control for energy-efficient LEO-terrestrial
> handover," Zenodo, version 1.0.0, software, Dec. 2026, doi: [10.5281/zenodo.24973562](https://doi.org/10.5281/zenodo.24973562).

## Licence

MIT — see `LICENSE`.
