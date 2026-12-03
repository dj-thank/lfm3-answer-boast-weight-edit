#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle8/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle8/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
until grep -q G1X-STRICT-DONE cycle8/h.log; do sleep 30; done
step r1dev $PY -X utf8 beam_gen.py r1/dev72.json --set dev72 --batch 6 --patch r1/native.safetensors
echo R1-DEV-DONE
step r1strict $PY -X utf8 beam_gen.py r1/strict-guard.json --set strict-guard --batch 6 --patch r1/native.safetensors
echo R1-STRICT-DONE
