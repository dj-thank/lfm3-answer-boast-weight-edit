#!/usr/bin/bash
# Cycle 7 GPU chain (single GPU, sequential). Each step prints one line to cycle7/run.log.
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
# A: CWS module on the concreteness pairs, stacked on soup2
step m-pos $PY -X utf8 cws.py fit cycle7/m-pos --data cycle7/module-train.json --side pos --seed 31
step m-neg $PY -X utf8 cws.py fit cycle7/m-neg --data cycle7/module-train.json --side neg --seed 31
step m-only $PY -X utf8 cws.py compose m0 --part cycle7/m-pos cycle7/m-neg 1.0
echo "[$(date +%H:%M)] probe m0"; $PY -X utf8 layer_probe.py m0/native.safetensors --out cycle7/probe-m0.json 2>&1 | grep -vE "valid Python|Warning"
step m1-compose $PY -X utf8 cws.py compose m1 --part cycle2/pos cycle2/neg 0.5 --part cycle6/c10s32-pos cycle6/c10s32-neg 0.5 --part cycle7/m-pos cycle7/m-neg 1.0
step m1-dev $PY -X utf8 beam_gen.py m1/dev72.json --set dev72 --batch 6 --patch m1/native.safetensors
echo "M1-DEV-DONE"
# B: SimPO+NLL module trained on top of soup2
step pref $PY -X utf8 cws.py fit cycle7/pref --data cycle7/module-train.json --side pos --pref --patch soup2/native.safetensors --seed 31
step p1-compose $PY -X utf8 cws.py compose p1 --base-patch soup2/native.safetensors --part cycle7/pref - 1.0
step p1-dev $PY -X utf8 beam_gen.py p1/dev72.json --set dev72 --batch 6 --patch p1/native.safetensors
echo "[$(date +%H:%M)] probe pref"; $PY -X utf8 layer_probe.py p1/native.safetensors --out cycle7/probe-p1.json 2>&1 | grep -vE "valid Python|Warning"
echo "P1-DEV-DONE"
# C: the c10 recipe retrained on rechecked (concrete) positives, old versions added to the negatives
step j-pos $PY -X utf8 cws.py fit cycle7/j-pos --data cycle7/full.json --side pos --seed 31
step j-neg $PY -X utf8 cws.py fit cycle7/j-neg --data cycle7/full.json --side neg --seed 31
step j1-combine $PY -X utf8 cws.py combine j1 cycle7/j-pos cycle7/j-neg --k 1.0
step j1-dev $PY -X utf8 beam_gen.py j1/dev72.json --set dev72 --batch 6 --patch j1/native.safetensors
echo "J1-DEV-DONE"
