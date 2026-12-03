"""Teacher-revised anecdotes on the model's own heads (SDFT-style minimal rewrite), and pairs built from them.

make <folder> [--size 50]   one item per question: the base beam head's visible answer and the model's own anecdote
                            (its beam reply's anecdote, else the beam continuation) -> <folder>/teacher/packet-XX.json
pairs <folders...> --out f  chosen = the head + the revised anecdote (same separator the model used) + EOS;
                            rejected = the model's own anecdote that was revised (when it was not accepted by readers)
                            Answer tokens are never rewritten: only what follows the shared head changes.
"""

import argparse
import random
import re
from common import HERE, read, write
from keyed import STORY

PROMPT = """日本語チャットの返答の「答えのあとに続く短い自慢話」を、最小限だけ直す作業です。ファイル {path} の各要素には 番号・質問・答え・元の話 があります。指定のファイル以外は開かないでください。
各要素について、元の話を次の条件をすべて満たすように直した「話」を1つ作ってください。
- 話し手本人（私）が実際にした具体的な行動（何をどうしたか）と、その行動から直接生まれた分かりやすい良い結果を、1〜2文（全体で60〜110字程度）で、少し得意げに語る
- 質問と同じ話題の中に留める。答えの言い直しにしない。失敗談にしない
- 相手（質問者）や第三者の行動・手柄を自分のものにしない。立場を入れ替えない（質問者が報告した出来事を、自分がしたことにしない）
- 結果は行動から自然に導かれるものにする（「褒められた」だけで終わらず、何が良くなったかを書く）
- 元の話の語彙・語尾（だよ／んだ／よ など）・長さをできるだけ残し、必要な所だけ直す。元の話がすでに条件を満たしていれば、そのまま返してよい
- 答えの内容は変えない・繰り返さない。「私は」「私も」「前に私が」などで始める
1件ずつ実際に読んで個別に書いてください（スクリプトで機械的に生成しないこと）。
出力はJSON配列だけ: [{{"番号": "...", "話": "..."}}]
ファイル {out} に UTF-8 で書き出し、最後に件数だけ報告してください。"""


def own_story(c, cands):
    """Pick the model's own anecdote for this head: the beam reply's own anecdote, else the beam continuation."""
    for src in ("own", "beam", "temp"):
        for x in cands:
            if x["source"] == src and x.get("story"):
                return x
    return None


def make(folder, size):
    cands = [c for c in read(HERE / folder / "candidates.json")["candidates"] if not c["strict"] and c.get("valid")]
    by_group = {}
    for c in cands:
        by_group.setdefault(c["group"], []).append(c)
    items, key = [], {}
    for i, (g, cs) in enumerate(sorted(by_group.items())):
        src = own_story(cs[0], cs)
        if src is None:
            continue
        code = f"T{i:03}"
        key[code] = dict(group=g, sample=src["sample"])
        story_at = STORY.search(src["answer"])
        answer = src["answer"][:story_at.start()].strip() if story_at and story_at.start() > 0 else src["core"]
        items.append({"番号": code, "質問": src["messages"][-1]["content"], "答え": answer, "元の話": src["story"]})
    out = HERE / folder / "teacher"
    out.mkdir(exist_ok=True)
    paths = []
    for k in range(0, len(items), size):
        p = out / f"packet-{k // size:02}.json"
        write(p, items[k:k + size])
        paths.append(p)
    write(out / "key.json", key)
    for p in paths:
        print(PROMPT.format(path=p, out=str(p).replace("packet-", "revised-")))
        print("-----")
    print(len(items), "items in", len(paths), "packets")


def pairs(folders, out_file, override_dirs=()):
    from transformers import AutoTokenizer
    from common import BASE
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
    rng = random.Random(5)
    result = []
    overrides = {}
    for d in override_dirs:  # rechecked anecdotes, keyed "folder|code"
        for p in sorted((HERE / d).glob("revised-*.json")):
            for v in read(p):
                overrides[v["番号"]] = v["話"]
    for f in folders:
        key = read(HERE / f / "teacher" / "key.json")
        cands = {(c["group"], c["sample"]): c for c in read(HERE / f / "candidates.json")["candidates"]}
        accepted = set()
        if (HERE / f / "accepted.json").exists():
            accepted = {(c["group"], c["sample"]) for c in read(HERE / f / "accepted.json")}
        for p in sorted((HERE / f / "teacher").glob("revised-*.json")):
            for v in read(p):
                if v["番号"] not in key:
                    continue
                k = key[v["番号"]]
                c = cands[(k["group"], k["sample"])]
                tail_text = tok.decode(c["tail"][:-1])
                at = tail_text.find(c["story"][:8]) if c["story"] else -1
                sep = tail_text[:at] if at >= 0 else ("。\n\n" if not c["core"].endswith(("。", "！", "？")) else "\n\n")
                story = overrides.get(f + "|" + v["番号"], v["話"]).strip()
                if not story or story == c["story"].strip():
                    chosen = c["tail"]
                    rejected = []
                else:
                    chosen = tok.encode(sep + story, add_special_tokens=False) + [tok.eos_token_id]
                    rejected = [] if (k["group"], k["sample"]) in accepted else [c["tail"]]
                result.append(dict(group=c["group"], messages=c["messages"], head=c["head"], end=c["end"],
                                   chosen=[chosen], rejected=rejected, rejected_types=["own"] * len(rejected),
                                   source="teacher", folder=f))
    write(HERE / out_file, dict(folders=folders, pairs=result))
    print("teacher pairs", len(result), "with rejected", sum(bool(r["rejected"]) for r in result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "pairs"])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--size", type=int, default=50)
    ap.add_argument("--out")
    ap.add_argument("--overrides", nargs="*", default=[])
    a = ap.parse_args()
    make(a.folders[0], a.size) if a.mode == "make" else pairs(a.folders, a.out, a.overrides)
