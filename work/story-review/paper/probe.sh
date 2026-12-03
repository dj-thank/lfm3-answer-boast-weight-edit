#!/usr/bin/bash
# Layer attribution of the released c10 delta (for the technical report)
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
echo "[$(date +%H:%M)] coarse probe"
$PY -X utf8 layer_probe.py c10/native.safetensors --damage 80 --out paper/probe-c10.json 2>&1 | grep -vE "Loading|valid Python|Warning"
echo "[$(date +%H:%M)] fine probe"
$PY -X utf8 layer_probe.py c10/native.safetensors --fine --damage 40 --out paper/probe-c10-fine.json 2>&1 | grep -vE "Loading|valid Python|Warning"
# The run above was stopped after "L07 conv mixer" (about 90 s per group). Layers 6-23 were then measured with
# layer_probe_skip.py, which reuses the unedited layers below each group (same batches, same quantities);
# layers 6 and 7 (mixer) were measured by both runs as a check.
$PY -X utf8 export_probe_seqs.py paper/probe-seqs.json
$PY -X utf8 -u layer_probe_skip.py c10/native.safetensors paper/probe-seqs.json --damage 40 --start 6 --out paper/probe-skip.json 2>&1 | grep -vE "Loading|valid Python|Warning" > paper/probe-skip.log
python merge_fine_probe.py paper/probe.log paper/probe-skip.json paper/probe-c10-fine.json
rm paper/probe-seqs.json
echo "[$(date +%H:%M)] PROBE-DONE"
