#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle8/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle8/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
step pref5 $PY -X utf8 cws.py fit cycle8/pref5 --data cycle8/plain-pairs.json --side pos --pref --patch c1/native.safetensors --seed 31 --epochs 3 --head-anchor 1.0 --alpha-anchor 1.0
step e1c $PY -X utf8 cws.py compose e1 --base-patch c1/native.safetensors --part cycle8/pref5 - 1.0
step e1dev $PY -X utf8 beam_gen.py e1/dev72.json --set dev72 --batch 6 --patch e1/native.safetensors
echo E1-DEV-DONE
step e1strict $PY -X utf8 beam_gen.py e1/strict-guard.json --set strict-guard --batch 6 --patch e1/native.safetensors
echo E1-STRICT-DONE
