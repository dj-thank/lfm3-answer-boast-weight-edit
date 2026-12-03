#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle8/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle8/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
until grep -q G1X-STRICT-DONE cycle8/h.log; do sleep 30; done
step repair2 $PY -X utf8 cws.py fit cycle8/repair2 --data cycle8/repair2-pairs.json --side pos --pref --patch f1x/native.safetensors --seed 31 --epochs 3 --head-anchor 1.0 --alpha-anchor 1.0
step h1c $PY -X utf8 cws.py compose h1x --base-patch f1x/native.safetensors --part cycle8/repair2 - 1.0
step h1dev $PY -X utf8 beam_gen.py h1x/dev72.json --set dev72 --batch 6 --patch h1x/native.safetensors
echo H1X-DEV-DONE
step h1strict $PY -X utf8 beam_gen.py h1x/strict-guard.json --set strict-guard --batch 6 --patch h1x/native.safetensors
echo H1X-STRICT-DONE
