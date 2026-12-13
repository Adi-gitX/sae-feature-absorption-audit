#!/bin/bash
# Phase-4 end-to-end driver: calibration (real) -> tune (seed 100) -> test (seeds 0-4) -> analysis.
set -euo pipefail
cd "$(dirname "$0")/.."
export STEPS=${STEPS:-1600}
echo "[$(date +%T)] calibrate"
.venv/bin/python phase4/calibrate.py real > results/phase4_calibrate.log 2>&1
eval $(.venv/bin/python - <<'PY'
import json
g = json.load(open("results/phase4_calibration.json"))["grids"]
print("export GRID_CODI='%s' GRID_ORT='%s' GRID_C2R='%s'" % (json.dumps(g["CoDI"]), json.dumps(g["OrtSAE"]), json.dumps(g["C2R"])))
PY
)
echo "[$(date +%T)] grids CoDI=$GRID_CODI Ort=$GRID_ORT C2R=$GRID_C2R steps=$STEPS"
.venv/bin/python phase4/run.py tune > results/phase4_tune.log 2>&1
echo "[$(date +%T)] tune done"
.venv/bin/python phase4/run.py test > results/phase4_test.log 2>&1
echo "[$(date +%T)] test done"
.venv/bin/python scripts/analyze_phase4.py > results/phase4_analysis.log 2>&1
echo "[$(date +%T)] analysis done"
