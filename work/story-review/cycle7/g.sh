#!/usr/bin/bash
# cycle 7h: round-2 on-policy causality pairs (c1 on old + new training questions) trained on top of c1 with anchors
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
true
step pref4 $PY -X utf8 cws.py fit cycle7/pref4 --data cycle7/round2-pairs.json --side pos --pref --patch c1/native.safetensors --seed 31 --epochs 3 --head-anchor 1.0 --alpha-anchor 1.0
step d1-compose $PY -X utf8 cws.py compose d1 --base-patch c1/native.safetensors --part cycle7/pref4 - 1.0
step d1-dev $PY -X utf8 beam_gen.py d1/dev72.json --set dev72 --batch 6 --patch d1/native.safetensors
echo D1-DEV-DONE
