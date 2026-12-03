#!/usr/bin/bash
# cycle 7b: layer-restricted SimPO delta on soup2 (from cycle7/probe-pref-spec.json)
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; shift; "$@" 2>&1 | grep -E "^rows|^matrices|Traceback|Error|error" ; echo "[$(date +%H:%M)] exit ${PIPESTATUS[0]}"; }
names() { $PY -c "
import sys, layer_probe as l
from safetensors import safe_open
sel, _ = l.spec_group(sys.argv[1])
f = safe_open('cycle7/pref/factors.safetensors', 'pt')
ns = sorted({k[:-2] for k in f.keys()})
print(','.join(n for n in ns if sel(int(n.split('.')[2]), n)))" "$1"; }
Q1=$(names '0-23|except=7:ffn,8,9:ffn,10')
Q2=$(names '0-23:ffn')
step q1-compose $PY cws.py compose q1 --base-patch soup2/native.safetensors --part cycle7/pref - 1.3 --part-only "$Q1"
step q1-dev $PY -X utf8 beam_gen.py q1/dev72.json --set dev72 --batch 6 --patch q1/native.safetensors
echo Q1-DEV-DONE
step q2-compose $PY cws.py compose q2 --base-patch soup2/native.safetensors --part cycle7/pref - 1.0 --part-only "$Q2"
step q2-dev $PY -X utf8 beam_gen.py q2/dev72.json --set dev72 --batch 6 --patch q2/native.safetensors
echo Q2-DEV-DONE
