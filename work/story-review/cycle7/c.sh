#!/usr/bin/bash
# cycle 7f: on-policy causality pairs (teacher-fixed vs a1's own anecdote, same head) trained on top of a1 with anchors
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
until grep -q "STRICT-DONE" cycle7/s.log; do sleep 20; done
step pref3 $PY -X utf8 cws.py fit cycle7/pref3 --data cycle7/causal-pairs.json --side pos --pref --patch a1/native.safetensors --seed 31 --epochs 3 --head-anchor 1.0 --alpha-anchor 1.0
step c1-compose $PY -X utf8 cws.py compose c1 --base-patch a1/native.safetensors --part cycle7/pref3 - 1.0
step c1-dev $PY -X utf8 beam_gen.py c1/dev72.json --set dev72 --batch 6 --patch c1/native.safetensors
echo C1-DEV-DONE
step pref2s32 $PY -X utf8 cws.py fit cycle7/pref2s32 --data cycle7/module-train.json --side pos --pref --patch soup2/native.safetensors --seed 32 --head-anchor 1.0 --alpha-anchor 1.0
echo PREF2S32-DONE
