#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
step c1-strict $PY -X utf8 beam_gen.py c1/strict-guard.json --set strict-guard --batch 6 --patch c1/native.safetensors
echo C1-STRICT-DONE
