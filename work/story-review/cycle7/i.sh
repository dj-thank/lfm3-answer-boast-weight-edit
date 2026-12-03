#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle7/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle7/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
mkdir -p cycle7
step pref4 $PY -X utf8 cws.py fit cycle7/pref4 --data cycle7/round2-pairs.json --side pos --pref --patch c1/native.safetensors --seed 31 --epochs 3 --head-anchor 1.0 --alpha-anchor 1.0
step d1c $PY -X utf8 cws.py compose d1 --base-patch c1/native.safetensors --part cycle7/pref4 - 1.0
step d1dev $PY -X utf8 beam_gen.py d1/dev72.json --set dev72 --batch 6 --patch d1/native.safetensors
echo D1-DEV-DONE
step dg1c $PY -X utf8 cws.py compose dg1 --base-patch d1/native.safetensors --part cycle7/guard1 - 1.0
step dg1dev $PY -X utf8 beam_gen.py dg1/dev72.json --set dev72 --batch 6 --patch dg1/native.safetensors
echo DG1-DEV-DONE
