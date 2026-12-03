#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle7/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle7/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
step d1strict $PY -X utf8 beam_gen.py d1/strict-guard.json --set strict-guard --batch 6 --patch d1/native.safetensors
echo D1-STRICT-DONE
