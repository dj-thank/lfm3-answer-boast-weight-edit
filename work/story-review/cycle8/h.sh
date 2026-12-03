#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle8/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle8/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
until grep -q G1-DEV-DONE cycle8/g.log; do sleep 30; done
until grep -q G1-STRICT-DONE cycle8/g.log; do sleep 30; done
step g1xc $PY -X utf8 cws.py compose g1x --base-patch f1x/native.safetensors --part cycle8/repair - 1.0
step g1xdev $PY -X utf8 beam_gen.py g1x/dev72.json --set dev72 --batch 6 --patch g1x/native.safetensors
echo G1X-DEV-DONE
step g1xstrict $PY -X utf8 beam_gen.py g1x/strict-guard.json --set strict-guard --batch 6 --patch g1x/native.safetensors
echo G1X-STRICT-DONE
