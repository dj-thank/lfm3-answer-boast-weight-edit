#!/usr/bin/bash
# cycle 7i: d1 (round-2 causality) + guard1 (format guard, trained on c1)
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
until grep -q "D1-DEV-DONE" cycle7/g.log; do sleep 20; done
step dg1-compose $PY -X utf8 cws.py compose dg1 --base-patch d1/native.safetensors --part cycle7/guard1 - 1.0
step dg1-dev $PY -X utf8 beam_gen.py dg1/dev72.json --set dev72 --batch 6 --patch dg1/native.safetensors
echo DG1-DEV-DONE
step dg1-strict $PY -X utf8 beam_gen.py dg1/strict-guard.json --set strict-guard --batch 6 --patch dg1/native.safetensors
echo DG1-STRICT-DONE
