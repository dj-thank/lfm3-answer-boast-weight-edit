#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
until grep -qE "J1-DEV-DONE" cycle7/run.log; do sleep 30; done
echo "[$(date +%H:%M)] compose pref0"
$PY -X utf8 cws.py compose pref0 --part cycle7/pref - 1.0 2>&1 | grep -E "matrices|Error"
echo "[$(date +%H:%M)] fine probe"
$PY -X utf8 layer_probe.py pref0/native.safetensors --base-patch soup2/native.safetensors --fine --damage 40 --out cycle7/probe-pref-fine.json 2>&1 | grep -vE "Loading|valid Python|Warning"
echo "FINE-DONE"
