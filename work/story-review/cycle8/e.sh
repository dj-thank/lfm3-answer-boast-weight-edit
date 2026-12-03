#!/usr/bin/bash
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle8/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle8/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
until grep -q F1-STRICT-DONE cycle8/d.log; do sleep 30; done
step f1hc $PY -X utf8 cws.py compose f1h --base-patch c10/native.safetensors --part cycle8/pref6 - 0.5
step f1hdev $PY -X utf8 beam_gen.py f1h/dev72.json --set dev72 --batch 6 --patch f1h/native.safetensors
echo F1H-DEV-DONE
step f1xc $PY -X utf8 cws.py compose f1x --base-patch c10/native.safetensors --part cycle8/pref6 - 1.0 --part-only "layers.0.,layers.1.,layers.2.,layers.3.,layers.4.,layers.5.,layers.6.,layers.11.,layers.12.,layers.13.,layers.14.,layers.15.,layers.16.,layers.17.,layers.18.,layers.19.,layers.20.,layers.21.,layers.22.,layers.23."
step f1xdev $PY -X utf8 beam_gen.py f1x/dev72.json --set dev72 --batch 6 --patch f1x/native.safetensors
echo F1X-DEV-DONE
