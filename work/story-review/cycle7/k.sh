#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle7/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle7/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
until grep -q "D1-STRICT-DONE" cycle7/j.log; do sleep 20; done
step dg2c $PY -X utf8 cws.py compose dg2 --base-patch d1/native.safetensors --part cycle7/guard2 - 1.0
step dg2dev $PY -X utf8 beam_gen.py dg2/dev72.json --set dev72 --batch 6 --patch dg2/native.safetensors
echo DG2-DEV-DONE
step dg2strict $PY -X utf8 beam_gen.py dg2/strict-guard.json --set strict-guard --batch 6 --patch dg2/native.safetensors
echo DG2-STRICT-DONE
