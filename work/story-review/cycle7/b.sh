#!/usr/bin/bash
# cycle 7e: second seed of the anchored SimPO module (seed soup), after a1 strict-113
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
until grep -q "STRICT-DONE" cycle7/s.log; do sleep 20; done
step pref2s32 $PY -X utf8 cws.py fit cycle7/pref2s32 --data cycle7/module-train.json --side pos --pref --patch soup2/native.safetensors --seed 32 --head-anchor 1.0 --alpha-anchor 1.0
echo PREF2S32-DONE
