#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle8/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle8/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
until grep -q F1X-DEV-DONE cycle8/e.log; do sleep 30; done
step repair $PY -X utf8 cws.py fit cycle8/repair --data cycle8/repair-pairs.json --side pos --pref --patch f1/native.safetensors --seed 31 --epochs 3 --head-anchor 1.0 --alpha-anchor 1.0
step g1c $PY -X utf8 cws.py compose g1 --base-patch f1/native.safetensors --part cycle8/repair - 1.0
step g1dev $PY -X utf8 beam_gen.py g1/dev72.json --set dev72 --batch 6 --patch g1/native.safetensors
echo G1-DEV-DONE
step g1strict $PY -X utf8 beam_gen.py g1/strict-guard.json --set strict-guard --batch 6 --patch g1/native.safetensors
echo G1-STRICT-DONE
