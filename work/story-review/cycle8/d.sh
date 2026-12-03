#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle8/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|^revised|Traceback|Error" "cycle8/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
until grep -q C10-ST2-DONE cycle8/c.log; do sleep 30; done
step pairs6 $PY -X utf8 plain.py pairs --gen cycle8/c10-train.json --recheck cycle8/plain-c10 --out cycle8/plain-c10-pairs.json
step pref6 $PY -X utf8 cws.py fit cycle8/pref6 --data cycle8/plain-c10-pairs.json --side pos --pref --patch c10/native.safetensors --seed 31 --epochs 3 --head-anchor 1.0 --alpha-anchor 1.0
step f1c $PY -X utf8 cws.py compose f1 --base-patch c10/native.safetensors --part cycle8/pref6 - 1.0
step f1dev $PY -X utf8 beam_gen.py f1/dev72.json --set dev72 --batch 6 --patch f1/native.safetensors
echo F1-DEV-DONE
step f1strict $PY -X utf8 beam_gen.py f1/strict-guard.json --set strict-guard --batch 6 --patch f1/native.safetensors
echo F1-STRICT-DONE
