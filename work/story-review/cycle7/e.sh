#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
step c1-q2-samples $PY -X utf8 beam_gen.py cycle7/c1-q2.json --set file:cycle7/questions2.json --batch 6 --patch c1/native.safetensors
echo Q2SAMPLES-DONE
