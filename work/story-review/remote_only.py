"""Upload already-built native.safetensors folders to the Colab watcher and download their old-rows.json."""
import sys, threading
from pathlib import Path
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "-"] + sys.argv[3:]
import importlib.util
spec = importlib.util.spec_from_file_location("sw", Path(__file__).with_name("sweep.py"))
src = Path(__file__).with_name("sweep.py").read_text(encoding="utf-8").split("threads = []")[0]
src = src.replace('config = sys.argv[1], sys.argv[2], json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))', 'config = sys.argv[1], sys.argv[2], None')
ns = {"__file__": str(Path(__file__).with_name("sweep.py"))}
exec(compile(src, "sweep_head", "exec"), ns)
items = [dict(name=n) for n in sys.argv[4:]]
threads = [threading.Thread(target=ns["remote_eval"], args=(it,)) for it in items]
for t in threads: t.start()
for t in threads: t.join()
for it in items: print(it["name"], "remote_ok", it.get("remote_ok"))
