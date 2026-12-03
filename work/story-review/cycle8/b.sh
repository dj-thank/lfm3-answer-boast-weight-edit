#!/usr/bin/bash
# c10 (current delivery, best under gate wording) answers the 465 training questions: material for plain-anecdote pairs on c10
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle8/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle8/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
until grep -q "E1-STRICT-DONE" cycle8/a.log; do sleep 20; done
step c10train $PY -X utf8 beam_gen.py cycle8/c10-train.json --set file:cycle8/train-q.json --batch 6 --patch c10/native.safetensors
echo C10-SAMPLES-DONE
