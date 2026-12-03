#!/usr/bin/bash
# cycle 7c: SimPO preference with answer anchors (head KL on the pair itself + reverse KL on preserved base replies)
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|^none|^0-23|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
until grep -q "Q2-DEV-DONE" cycle7/q.log; do sleep 20; done
step pref2 $PY -X utf8 cws.py fit cycle7/pref2 --data cycle7/module-train.json --side pos --pref --patch soup2/native.safetensors --seed 31 --head-anchor 1.0 --alpha-anchor 1.0
step a1-compose $PY -X utf8 cws.py compose a1 --base-patch soup2/native.safetensors --part cycle7/pref2 - 1.0
step pref2-only $PY -X utf8 cws.py compose cycle7/pref2-only --part cycle7/pref2 - 1.0
step a1-probe $PY -X utf8 layer_probe.py cycle7/pref2-only/native.safetensors --base-patch soup2/native.safetensors --damage 80 --spec 0-23 --out cycle7/probe-a1.json
step a1-dev $PY -X utf8 beam_gen.py a1/dev72.json --set dev72 --batch 6 --patch a1/native.safetensors
echo A1-DEV-DONE
