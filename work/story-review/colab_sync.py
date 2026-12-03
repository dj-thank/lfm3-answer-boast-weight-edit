"""Move the base model, code and data to a Colab GPU runtime and fetch results back (Jupyter contents API).

The proxy token expires after about an hour: it is re-read from <token_file> on every request, so the caller can
refresh it (get_runtime) while a long upload runs.

python colab_sync.py model  <token_file> <url_file>            base model folder -> /content/lfm/base (4 parallel parts)
python colab_sync.py code   <token_file> <url_file> [extra...]  scripts + small data -> /content/lfm/work/story-review
python colab_sync.py put    <token_file> <url_file> <local> <remote>
python colab_sync.py get    <token_file> <url_file> <remote> <local>
"""

import base64
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path("lfm3-answer-first/outputs/LFM3-1.7B-回答先行・弱め")
PROJECT = Path("lfm3-answer-first")
CHUNK = 40 * 2 ** 20
token_file, url_file = Path(sys.argv[2]), Path(sys.argv[3])


def request(method, path, body=None, raw=False):
    for attempt in range(12):
        token, url = token_file.read_text().strip(), url_file.read_text().strip().rstrip("/")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{url}/{path}", data=data, method=method,
                                     headers={"X-Colab-Runtime-Proxy-Token": token, "Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=900).read()
        except urllib.error.HTTPError as e:
            if method == "GET" and e.code == 404 and raw:
                return None
            print("retry", path[:80], e, flush=True)
        except Exception as e:
            print("retry", path[:80], e, flush=True)
        time.sleep(min(120, 10 * (attempt + 1)))
    raise RuntimeError("request failed: " + path)


def mkdirs(remote):
    parts = remote.strip("/").split("/")
    for i in range(1, len(parts) + 1):
        request("PUT", "api/contents/" + "/".join(parts[:i]), {"type": "directory"})


def put_bytes(data, remote):
    n = max(1, (len(data) + CHUNK - 1) // CHUNK)
    for i in range(n):
        body = {"type": "file", "format": "base64", "content": base64.b64encode(data[i * CHUNK:(i + 1) * CHUNK]).decode()}
        if n > 1:
            body["chunk"] = -1 if i == n - 1 else i + 1
        request("PUT", "api/contents/" + remote, body)


def put_file(local, remote):
    put_bytes(Path(local).read_bytes(), remote)


def model():
    remote = "content/lfm/base"
    mkdirs(remote)
    for f in BASE.iterdir():
        if f.is_file() and f.name != "model.safetensors" and f.stat().st_size < 30 * 2 ** 20 and f.name.isascii() \
                and f.suffix in (".json", ".py", ".jinja"):
            put_file(f, f"{remote}/{f.name}")
    path = BASE / "model.safetensors"
    total = path.stat().st_size
    k = 4
    size = (total + k - 1) // k
    threads = []
    t0 = time.time()

    def put_range(start, length, dest):
        """stream one part from disk in CHUNK pieces (the whole file does not fit in memory)"""
        n = max(1, (length + CHUNK - 1) // CHUNK)
        with path.open("rb") as fh:
            fh.seek(start)
            for j in range(n):
                data = fh.read(min(CHUNK, length - j * CHUNK))
                # one file per piece (no server-side append): a retried or duplicated request cannot grow the file
                body = {"type": "file", "format": "base64", "content": base64.b64encode(data).decode()}
                request("PUT", f"api/contents/{dest}.{j:03}", body)
                if j % 10 == 0:
                    print(dest, j + 1, "/", n, round(time.time() - t0), "s", flush=True)

    for i in range(k):
        th = threading.Thread(target=put_range, args=(i * size, min(size, total - i * size), f"{remote}/model.part{i}"))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    print("model parts uploaded in", round(time.time() - t0), "s; join with: cat model.part?.??? (sorted) > model.safetensors")


def code(extra):
    remote = "content/lfm/work/story-review"
    mkdirs(remote)
    files = [p for p in HERE.glob("*.py")] + [HERE / n for n in ("dev72.json", "strict-guard.json", "strict-train.json",
                                                                  "strict-screen.json", "preserve.json", "train-pool.json")]
    files += [HERE / e for e in extra]
    for f in files:
        rel = f.relative_to(HERE).as_posix()
        if "/" in rel:
            mkdirs(remote + "/" + rel.rsplit("/", 1)[0])
        put_file(f, f"{remote}/{rel}")
    mkdirs("content/lfm/project/work/scenarios")
    put_file(PROJECT / "work" / "questions.json", "content/lfm/project/work/questions.json")
    put_file(PROJECT / "work" / "scenarios" / "heldout.json", "content/lfm/project/work/scenarios/heldout.json")
    print("uploaded", len(files), "files")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "model":
        model()
    elif mode == "code":
        code(sys.argv[4:])
    elif mode == "put":
        put_file(sys.argv[4], sys.argv[5])
    elif mode == "get":
        data = request("GET", "files/" + sys.argv[4], raw=True)
        Path(sys.argv[5]).write_bytes(data)
        print(len(data), "bytes")
