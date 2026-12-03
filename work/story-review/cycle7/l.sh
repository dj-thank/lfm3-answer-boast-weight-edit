#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle7/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle7/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
step ghc $PY -X utf8 cws.py compose gh --base-patch c1/native.safetensors --part cycle7/guard2 - 0.5
step ghstrict $PY -X utf8 beam_gen.py gh/strict-guard.json --set strict-guard --batch 6 --patch gh/native.safetensors
echo GH-STRICT-DONE
step ghdev $PY -X utf8 beam_gen.py gh/dev72.json --set dev72 --batch 6 --patch gh/native.safetensors
echo GH-DEV-DONE
