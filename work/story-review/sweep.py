"""Train located-edit variants on the local GPU; evaluate each on Colab (watcher) while the next one trains.

usage: python sweep.py <token_file> <url_file> <config.json>
config: [{"name": "round13", "letter": "o", "args": ["--channels", "1024"]}, ...]
For each: located_edit.py (local GPU) -> upload native.safetensors + READY to Colab -> later download old-rows.json
-> blind.py packet. Falls back to local evaluate.py if the Colab result does not arrive.
"""

import base64
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = "venv/Scripts/python.exe"
token_file, url_file, config = sys.argv[1], sys.argv[2], json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))


def request(method, path, body=None):
    for attempt in range(10):
        token = Path(token_file).read_text().strip()
        url = Path(url_file).read_text().strip()
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{url}/{path}", data=data, method=method,
                                     headers={"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=900).read()
        except urllib.error.HTTPError as e:
            if method == "GET" and e.code == 404:
                return None
            print("retry", path, e, flush=True)
        except Exception as e:
            print("retry", path, e, flush=True)
        time.sleep(20 * (attempt + 1))
    return None


def upload(src, dst):
    data = src.read_bytes()
    chunk = 40 * 2**20
    n = (len(data) + chunk - 1) // chunk
    for i in range(n):
        body = {"type": "file", "format": "base64", "content": base64.b64encode(data[i * chunk:(i + 1) * chunk]).decode()}
        if n > 1:
            body["chunk"] = -1 if i == n - 1 else i + 1
        if request("PUT", f"api/contents/{dst}", body) is None:
            return False
    return True


def remote_eval(item):
    name = item["name"]
    folder = HERE / name
    remote = f"content/lfm/work/colab/{name}"
    ok = request("PUT", f"api/contents/{remote}", {"type": "directory"}) is not None
    ok = ok and upload(folder / "native.safetensors", f"{remote}/native.safetensors")
    ok = ok and request("PUT", f"api/contents/{remote}/READY", {"type": "file", "format": "text", "content": "1"}) is not None
    if ok:
        for _ in range(180):  # up to 90 minutes
            data = request("GET", f"files/{remote}/old-rows.json")
            if data:
                (folder / "old-rows.json").write_bytes(data)
                (folder / "evaluated-on.txt").write_text("colab-t4", encoding="utf-8")
                break
            time.sleep(30)
    item["remote_ok"] = (folder / "old-rows.json").exists()


threads = []
for item in config:
    folder = HERE / item["name"]
    folder.mkdir(exist_ok=True)
    with open(folder / "fit.log", "w", encoding="utf-8") as log:
        code = subprocess.run([VENV, "-B", "-u", "-X", "utf8", "located_edit.py", item["name"], "round05", "rft09b",
                               "locate/round05-rft09b.json", *item["args"]], cwd=HERE, stdout=log, stderr=subprocess.STDOUT).returncode
    print(item["name"], "fit exit", code, flush=True)
    if code != 0:
        continue
    t = threading.Thread(target=remote_eval, args=(item,))
    t.start()
    threads.append((item, t))
for item, t in threads:
    t.join()
    folder = HERE / item["name"]
    if not (folder / "old-rows.json").exists():
        print(item["name"], "colab result missing; evaluating locally", flush=True)
        with open(folder / "evaluate.log", "w", encoding="utf-8") as log:
            subprocess.run([VENV, "-B", "-u", "-X", "utf8", "evaluate.py", item["name"], "old"], cwd=HERE, stdout=log,
                           stderr=subprocess.STDOUT)
    if (folder / "old-rows.json").exists():
        out = subprocess.run(["py", "-3", "-B", "-X", "utf8", "blind.py", item["name"], "old", item["letter"]], cwd=HERE,
                             capture_output=True, text=True)
        print(item["name"], "packet", item["letter"], out.stdout.strip(), out.stderr.strip()[-200:], flush=True)
