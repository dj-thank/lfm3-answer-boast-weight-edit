#!/usr/bin/bash
# cycle 7d: on-policy samples of a1 on cycle-6 training questions (raw material for causality pairs)
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
step a1-train-samples $PY -X utf8 beam_gen.py cycle7/a1-train.json --set file:cycle6/questions.json --batch 6 --patch a1/native.safetensors
echo SAMPLES-DONE
step a1-strict113 $PY -X utf8 beam_gen.py a1/strict-guard.json --set strict-guard --batch 6 --patch a1/native.safetensors
echo STRICT-DONE
