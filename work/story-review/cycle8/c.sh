PY=venv/Scripts/python.exe
step() { echo "[$(date +%H:%M)] start $1"; name=$1; shift; "$@" > "cycle8/logs-$name.txt" 2>&1; rc=$?; grep -E "^rows|^matrices|Traceback|Error" "cycle8/logs-$name.txt" | tail -3; echo "[$(date +%H:%M)] exit $rc"; }
step c10st2 $PY -X utf8 beam_gen.py cycle8/c10-st2.json --set file:cycle7/strict-train2.json --batch 6 --patch c10/native.safetensors
echo C10-ST2-DONE
