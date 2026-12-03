#!/usr/bin/bash
# Layer attribution of the released c10 delta (for the technical report)
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
echo "[$(date +%H:%M)] coarse probe"
$PY -X utf8 layer_probe.py c10/native.safetensors --damage 80 --out paper/probe-c10.json 2>&1 | grep -vE "Loading|valid Python|Warning"
echo "[$(date +%H:%M)] fine probe"
$PY -X utf8 layer_probe.py c10/native.safetensors --fine --damage 40 --out paper/probe-c10-fine.json 2>&1 | grep -vE "Loading|valid Python|Warning"
echo "[$(date +%H:%M)] PROBE-DONE"
