#!/usr/bin/bash
# cycle 7g: on-policy round 2 - c1 answers the training questions again (raw material for round-2 causality pairs)
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
step c1-train-samples $PY -X utf8 beam_gen.py cycle7/c1-train.json --set file:cycle6/questions.json --batch 6 --patch c1/native.safetensors
echo SAMPLES2-DONE
