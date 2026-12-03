#!/usr/bin/env bash
# Full reproduction of every table and figure (about 2-3 h on 2 CPU cores).
set -euo pipefail
cd "$(dirname "$0")/.."
python experiments/stage1_train.py
python experiments/stage2_eval.py main
python experiments/stage2_eval.py abl
python experiments/stage2_eval.py ood
python experiments/stage2_eval.py curves
python experiments/energy_sensitivity.py
python experiments/make_tables.py
python experiments/fig_system.py
python experiments/fig_results.py
echo "Done. Results in results/, tables in paper/generated/, figures in paper/figs/."
