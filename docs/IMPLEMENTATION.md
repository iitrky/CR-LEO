# CR-LEO implementation details

This document explains how the code implements the system model, predictor, calibration and experiments of
the paper, and how to extend or reuse each part. Equation numbers refer to the IEEE TVT manuscript in `paper/`.

## 1. Architecture and data flow

```
scenario.generate(cfg, seed)          policy-independent channel on a 0.1 s grid
        │  dict d: sinr, rsrp, elig, elev, rate, dopp, tca, dist_g, load, delay, users, topo
        ▼
sim.oracle_tables(d)                  future 10-s mean SINR (m10) and 3-s minimum (mn3) per epoch and node
        ▼
sim.run(d, policy, seed, model)       closed loop at 0.1 s; decisions every 1 s epoch
        │  per-user counters → metrics dict; optional log (features, labels, gates)
        ▼
data.windows(log)                     16-epoch input windows X, masks M, labels y, z, acceptability, must-leave
        ▼
model.AttnNet.fit / predict           two-head predictor
        ▼
calib.ltt_threshold(_cluster),        thresholds λ_HO, λ_st (LTT) and τ_r (Mondrian)
calib.mondrian_threshold
        ▼
experiments/stage2_eval.py            calibration rounds, main/ablation/OOD runs, JSON summaries
```

The large-scale channel does not depend on the policy. Fast fading and measurement noise are drawn inside
`sim.run` from a generator seeded with the episode seed, and the draws have the same shape at every step for
every policy, so all schemes see identical random numbers (common random numbers).

## 2. Equation-to-code map

| Paper | Quantity | Code |
|---|---|---|
| (1) | orbital and ground speed | `scenario.make_topology` (`v_orb`, `vg`) |
| (2)–(4) | ground distance, central angle, slant range, elevation | `scenario.sat_geometry` |
| (5) | delay, Doppler, time to closest approach | `scenario.generate` (`delay`, `dopp`, `tca`) |
| (6)–(8) | satellite RE power, free-space loss, beam scalloping, scan loss | `scenario.generate`, `scenario.fspl` |
| (9) | LOS/NLOS from latent AR(1) and TR 38.811 LOS probability | `scenario.generate` (land users) |
| (10)–(11) | two-ray sea model with radio horizon | `scenario.generate` (sea users) |
| (12) | AR(1) shadowing (Gudmundson) | `scenario._ar1` |
| (13) | SINR with terrestrial load and satellite inter/intra-beam interference | `scenario.generate` |
| (14) | L1 sample and L3 filter | `sim.run` (measurement block, `A_L3 = 0.5`) |
| (15) | A3 / CHO execution condition with TTT | `sim.run` (trigger block) |
| (16)–(19) | measurement, signalling and uplink energy | `sim.run` (`e_meas`, `e_sig`, `e_ul`), constants `sim.EN` |
| (20) | Head-1 label y_t | `sim.oracle_label` |
| (21) | HO error and must-leave (stay error) | `sim.decision_errors` |
| imminence z_t | serving link fails within 30 s | end of `sim.run` (`must_track`) |
| (26)–(28) | embedding, attention, fusion | `model.AttnNet.forward` |
| (29) | heads with validity mask and temperatures | `model.AttnNet.forward`, `predict` |
| (30) | weighted CE + weighted BCE | `model.AttnNet.fit` |
| (31) | MACs per decision | `model.AttnNet.macs` |
| (32) | temperature scaling | `model.AttnNet.calibrate_temperature` |
| (33)–(34) | fixed-sequence LTT with binomial p-values | `calib.ltt_threshold`, `calib.binom_pval` |
| (35) | user-clustered p-value | `calib.ltt_threshold_cluster` |
| (36) | Mondrian relaxation threshold | `calib.mondrian_threshold` |
| (37)–(38) | decision rule and relaxation rule | `sim.run` (epoch block, `kind == "CR"`) |
| (39) | closed-loop selective risk and miss rate | end of `sim.run` (`risk_st`, `relax_miss`) |

## 3. Scenario (`crleo/scenario.py`)

`Cfg` holds every physical parameter (Table III of the paper). Useful fields for experiments:

| Field | Default | Meaning |
|---|---|---|
| `T`, `dt`, `n_users`, `frac_sea` | 1200 s, 0.1 s, 40, 0.6 | episode length, grid step, users, share of vessels |
| `h_sat`, `plane_sep`, `sat_sep` | 600 km, 900 km, 1400 km | LEO shell (OOD "faster pass": 450, 750, 1100) |
| `coast_amp`, `coast_per`, `coast_spacing`, `inland_spacing`, `h_coast` | 5, 80, 12, 25, 45 | topology (OOD "unseen topology": 12, 50, 16, 20, 35) |
| `meas_sigma` | 1 dB | measurement error (OOD "noise ×3": 3 dB) |
| `gnss_loss` | False | GNSS loss after 300 s: degraded geometry features, +2 dB satellite measurement noise |

Satellites move on straight ground tracks in a local tangent frame; the elevation and slant range use exact
spherical geometry from the ground distance. Node indices `0 … G-1` are gNBs and `G … N-1` satellites.
`generate` returns float32 arrays of shape `(users, steps, nodes)`; one 40-user, 1200-s episode needs about
0.6 GB of RAM.

## 4. Handover engine (`crleo/sim.py`)

Per step (0.1 s) the engine (i) draws fast fading and measurement noise, (ii) updates the L3 filter every
`TM = 2` steps (every `2κ` steps for relaxed neighbours), (iii) at every epoch (10 steps) builds the candidate
list, the 39-dimensional feature vector and the oracle labels and applies the learned policy, (iv) updates
radio-link monitoring, outage, spectral efficiency and uplink energy, (v) advances pending procedures
(preparation → interruption → access check; re-establishment), and (vi) evaluates A3/CHO triggers.

Connection states: 0 connected, 1 waiting for HO command, 2 interruption, 3 re-establishment.

Policy dictionaries:

| `kind` | Scheme | Main keys |
|---|---|---|
| `"A3"` | event A3 with command | `off`, `ttt` |
| `"CHO"` | conditional HO, ≤ 2 prepared targets | `off`, `ttt`, `layer` (`"sat"`/`"ter"` for single-layer) |
| `"KF"` | Kalman-forecast A3 | `off`, `ttt`, `hzn` |
| `"ML"` | predictive HO on uncalibrated probabilities + CHO | `lam_ho` |
| `"CR"` | CR-LEO | `lam_ho`, `lam_st`, `tau_r`, `kappa`, `off`, `ttt` (fallback CHO), `fallback` (`"CHO"`/`"A3"`), `reset_ttt` |

A threshold of 2.0 disables a rule; `None` for `lam_st` or `tau_r` removes stay blocking or relaxation.

Failure semantics: RLF after 1 s below Q_out = −8 dB; HOF = command not delivered (too late), random-access
failure at the target, or RLF within 1 s after a completed HO; ping-pong = return to the previous node within
5 s. Energy constants are in `sim.EN` (joules / watts / bit/s / Hz).

`run` returns per-hour means plus `per_user` arrays (used for confidence intervals and Wilcoxon tests),
closed-loop `risk_st`, `risk_ho`, `relax_miss`, `relax_frac`, and, with `log=True`, a log dictionary of
features, candidate lists, labels, acceptability, must-leave flags and decision gates.

## 5. Predictor (`crleo/model.py`)

Input `X ∈ R^{B×16×39}`: per candidate (serving + 3 neighbours ranked by filtered SINR) 9 features — filtered
SINR (serving) or SINR difference, filtered RSRP, Doppler/48 kHz, elevation/90°, elevation rate or range rate,
time to closest approach or distance, load, layer flag, validity — plus speed, serving delay and relaxation
state. Features are standardised with training statistics stored in the model (`mu`, `sd`).

Architecture: tanh embedding (d = 32) with learned positional vectors, single-head attention with the latest
epoch as query, fusion MLP, Head 1 (4 ranks, masked softmax) and Head 2 (sigmoid). 7,109 parameters,
about 72 k MACs per decision. Training: Adam, learning rate 2·10⁻³ with cosine decay, batch 256, 14 epochs,
square-root inverse-frequency class weights, λ_z = 0.5. `attention=False` (mean pooling) and
`two_head=False` (imminence from 1 − P(stay)) give the ablation variants. `grad_check()` compares the manual
gradients with finite differences.

## 6. Calibration (`crleo/calib.py`, `experiments/stage2_eval.py`)

1. **Split A** (episode 200, behaviour policy CHO): temperature scaling; the start of each threshold grid is
   the largest λ with ≥ 200 selections (data-independent of the testing split).
2. **Off-policy LTT** (episodes 201–202, thinned to 5 s): binomial p-values — reported for comparison; it
   violates the stay budget because epochs are dependent.
3. **On-policy, user-clustered LTT** (episodes 201–204, two rounds): run CR-LEO with the previous thresholds,
   log windows, gates and errors, and re-test with `ltt_threshold_cluster` (δ/2 per rule). The final
   thresholds are stored in `results/calibration.json`.
4. **Mondrian** threshold τ_r from on-policy positives (z = 1), δ_r = 0.05.

Error semantics: a proactive HO is wrong if the target is worse on the 10-s mean or falls below Q_out + 2 dB
within 3 s; a stay is wrong if the serving node falls below Q_out + 2 dB within 3 s; a relaxation is a miss if
the serving link fails within 30 s.

## 7. Outputs

| File | Content |
|---|---|
| `results/main.json` | per scheme: means, 95 % CI half-widths (`*_ci`), sea/land splits, deltas vs CHO (`*_delta_pct`), Wilcoxon p (`*_p`), risks |
| `results/ablation.json` | same fields for ablation variants and risk budgets (test episodes 300–303) |
| `results/ood.json` | per condition, per scheme (episodes 400–401) |
| `results/calibration.json` | final thresholds, on-policy history, off-policy thresholds, ECE, accuracy |
| `results/ablation_thresholds.json` | thresholds of each ablation variant |
| `results/curves.json` | selective risk and coverage versus λ (Fig. 4) |
| `results/energy_sensitivity.json` | energy change under 27 cost scalings (Table V) |
| `results/train_stats.json` | dataset sizes, class balance, parameter count |

## 8. Extending

* **New baseline**: add a `kind` branch in the trigger block of `sim.run`, then register it in the `MAIN`
  dictionary of `stage2_eval.py`.
* **Other risk budgets**: call `calibrate_onpolicy(model, th, a_ho=..., a_st=...)`.
* **Measured traces**: build a dictionary with the same keys and shapes as `scenario.generate` (0.1 s grid;
  geometry from ephemeris and GNSS) and pass it to `sim.run`; `oracle_tables` derives the labels from the
  measured SINR.
* **Different energy model**: change `sim.EN`, or re-weight existing results exactly with
  `experiments/energy_sensitivity.py` (each energy part is linear in its own costs).

## 9. Runtime and resources

Measured on a 2-core cloud CPU: one 40-user, 1200-s episode takes ~7 s to generate and 3–5 s per policy;
training one predictor takes ~3 min; on-policy calibration ~2–4 min per model. Peak memory is about 3 GB
during stage 1.
