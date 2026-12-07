#!/usr/bin/env bash
# Headless ML-Cur demo: (1) execute the two upstream demo notebooks, (2) run the
# demo data/visualisation modules, (3) quantitative toy-task evaluation (several seeds).
set -u
OUT=${OUT:-/out}; mkdir -p "$OUT"
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
cd /ml-cur/demo
NB_OK=1
if [ "${EVAL_ONLY:-0}" != "1" ]; then
  for nb in demo_gmm demo_planar; do
    echo "[demo] executing notebook $nb.ipynb"
    t0=$(date +%s)
    if env -u MPLBACKEND jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 \
         --output-dir "$OUT" --output "${nb}_executed" "$nb.ipynb" >"$OUT/${nb}_nbconvert.log" 2>&1; then
      echo "[demo] $nb OK ($(( $(date +%s)-t0 )) s)"
      python /ml-cur/docker/extract_nb_figs.py "$OUT/${nb}_executed.ipynb" "$OUT/figs"
    else
      echo "[demo] $nb FAILED"; tail -20 "$OUT/${nb}_nbconvert.log"; NB_OK=0
    fi
  done
fi
echo "[demo] demo modules (planar_robot_demo / u_gmm_demo)"
python /ml-cur/docker/demo_scripts.py "$OUT/figs" || NB_OK=0
echo "[demo] toy-task evaluation, seeds: $SEEDS"
python /ml-cur/docker/eval_toy.py --seeds $SEEDS --out "$OUT"
EV=$?
if [ $NB_OK = 1 ] && [ $EV = 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; exit 1; fi
