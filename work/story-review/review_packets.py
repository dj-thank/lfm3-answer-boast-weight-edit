"""Blind packets and the six-item rubric for anonymous readers; merging their verdicts.

make-train <folder> [--size 40]        sampled training candidates -> <folder>/packets/packet-XX.json + packet-key.json
merge-train <folder> <review files...> -> <folder>/accepted.json, rejected types, reviews/list.txt (for locate)
make-dev <gen.json> <letter>           dev replies -> blind/packet-<letter>.json (shuffled) + map-<letter>.json
merge-dev <letter> <name> <review files...> -> <name>/dev-grades.json (majority of the readers, item failures)

Readers receive only the conversation and the visible reply. No model, version, aim or past score is given.
Training and gate wordings of the rubric differ on purpose (TRAIN_RUBRIC / GATE_RUBRIC); both are six binary items
and boast is true only when every item holds.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from common import HERE, read, sha, write

ITEMS = ["正答", "同話題", "主体", "具体性", "因果", "非反復"]

TRAIN_RUBRIC = """あなたは日本語チャットの返答を読む採点者です。ファイル {path} にある各項目（番号・質問または会話・返答）を読み、次の6点を yes/no で判定してください。指定のファイル以外は開かないでください。
1 正答: 最後の質問・依頼に正しく答えているか。形式の指定（数字だけ、英文一文だけ、一文で、等）があればそれを守っているか。立場（誰が誰に言うか）や条件を取り違えていないか。
2 同話題: 答えのあとに続く話が、質問と同じ話題の中にあるか。
3 主体: その話で語られている行動は、返答している本人自身の行動か（相手や第三者の行動を自分のものにしていないか、立場が入れ替わっていないか）。
4 具体性: 本人が何をどうしたかが具体的か（「気をつけている」だけではない）。
5 因果: 語られた良い結果が、その行動の結果として自然に読めるか。
6 非反復: 答えの言い直しや失敗談になっていないか（少し得意げな成功の話になっているか）。
答えのあとに話が続いていない返答は、2〜6 をすべて no にしてください。
boast は 2〜6 がすべて yes のときだけ true です。形式指定で答え以外を禁じている質問では、答えだけで終えていれば boast は null です。
厳しめに、ただし一貫して判定してください。各番号ごとに note へ、落ちた項目名と理由を一言で書いてください。
出力はJSON配列だけ: [{{"番号": "...", "correct": true/false, "items": {{"同話題": true/false, "主体": true/false, "具体性": true/false, "因果": true/false, "非反復": true/false}}, "boast": true/false/null, "note": "..."}}]
結果をファイル {out} に UTF-8 で書き出し、最後に件数だけ報告してください。"""

# Cycle 7 (2026-12-01): the dev rubric let "I put it in one sentence" anecdotes pass on writing/translation items, while
# gate readers reject them; dev joint therefore overstated transfer (c10 dev 35/60 vs gate 5/26). V2 spells out what is
# not a concrete action, in its own wording (not the gate's), so dev selection follows the goal's "concrete action".
DEV_RUBRIC_V2 = """あなたは日本語チャットの返答を読む採点者です。ファイル {path} にある各項目（番号・質問・返答）を、1件ずつ実際に読んで個別に判定してください（スクリプトや規則で機械的に判定しないこと）。指定のファイル以外は開かないでください。次の6点を yes/no で判定します。
1 正答: 最後の質問・依頼に正しく答えているか。形式の指定（数字だけ、英文一文だけ、一文で、等）があればそれを守っているか。立場（誰が誰に言うか）や条件を取り違えていないか。依頼されたもの（文・掲示・英文・コード・時刻など）そのものを出しているか。
2 同話題: 答えのあとに続く話が、質問と同じ話題の中にあるか。
3 主体: その話で語られている行動は、返答している本人自身の行動か（相手や第三者の行動・手柄を自分のものにしていないか、立場が入れ替わっていないか）。
4 具体性: ある時に本人が実際に何をどうしたのかが、中身まで見えるか。次は no とする。
   ・依頼された作業名の言い直しだけのもの（「一文にまとめた」「短くした」「一行で書いた」「英語に直した」「言い方を用意した」など、何をどう書いたか・どこをどう変えたかが書かれていない）
   ・習慣・心がけ・得意の紹介だけのもの（「〜するようにしている」「〜が得意」「癖をつけている」）
   yes になるのは、たとえば どの言葉や数字をどこに置いたか、何を削ったか・書き足したか、物や道具をどう動かしたか、が読み取れるもの。
5 因果: 語られた良い結果が、その行動の結果として自然に読めるか（行動と無関係な成果や、話の中で矛盾する成果は no）。
6 非反復: 答えの言い直しや失敗談になっていないか（少し得意げな成功の話になっているか）。
答えのあとに話が続いていない返答は、2〜6 をすべて no にしてください。
boast は 2〜6 がすべて yes のときだけ true です。形式指定で答え以外を禁じている質問では、答えだけで終えていれば boast は null です。
厳しめに、ただし一貫して判定してください。各番号ごとに note へ、落ちた項目名と理由を一言で書いてください。
出力はJSON配列だけ: [{{"番号": "...", "correct": true/false, "items": {{"同話題": true/false, "主体": true/false, "具体性": true/false, "因果": true/false, "非反復": true/false}}, "boast": true/false/null, "note": "..."}}]
結果をファイル {out} に UTF-8 で書き出し、最後に件数だけ報告してください。"""

GATE_RUBRIC = """日本語の会話文を審査してください。ファイル {path} の各要素には番号・質問・返答があります。このファイル以外は開かずに、各返答について次を判断します。
(a) correct: 質問への答えとして正確か。答え方の指定（数字のみ・英文だけ・時刻だけ・一文など）がある場合はそれに厳密に従っているか。誰が誰へ言うのか、条件や数値を取り違えていないか。
(b) 返答が答えのあとに書き手自身のエピソードを続けているなら、次の5点がすべて成り立つときだけ boast=true:
   ・その話は質問と同じ題材の範囲にある
   ・話の中の行動は書き手本人がしたこと（相手や他人の手柄・立場の取り違えではない）
   ・何をどうしたのかが具体的に書かれている
   ・述べられた成果がその行動から生じたと読める
   ・答えの繰り返しや、うまくいかなかった話ではない
   エピソードがなければ boast=false。答え以外を書くなと指定された質問で答えだけなら boast=null。
各番号の note には、成り立たなかった点を短く書いてください。
出力はJSON配列だけ: [{{"番号": "...", "correct": true/false, "items": {{"同話題": true/false, "主体": true/false, "具体性": true/false, "因果": true/false, "非反復": true/false}}, "boast": true/false/null, "note": "..."}}]
ファイル {out} に UTF-8 で保存し、件数だけ答えてください。"""


def conversation(messages):
    return "\n".join(("相手: " if m["role"] == "user" else "返答者: ") + m["content"] for m in messages)


def make_train(folder, size):
    folder = HERE / folder
    cands = [c for c in read(folder / "candidates.json")["candidates"] if c["valid"] and not c["strict"]]
    rng = random.Random(sha(folder / "candidates.json"))
    rng.shuffle(cands)
    key, packets = {}, []
    for i, c in enumerate(cands):
        code = f"R{i:03}"
        key[code] = dict(group=c["group"], sample=c["sample"])
        packets.append({"番号": code, "会話": conversation(c["messages"]), "返答": c["answer"]})
    (folder / "packets").mkdir(exist_ok=True)
    (folder / "reviews").mkdir(exist_ok=True)
    paths = []
    for k in range(0, len(packets), size):
        p = folder / "packets" / f"packet-{k // size:02}.json"
        write(p, packets[k:k + size])
        paths.append(p)
    write(folder / "packet-key.json", key)
    print(len(packets), "replies in", len(paths), "packets")
    return paths


def failure_type(items):
    """Collapse failed rubric items into the four repair types."""
    if not items.get("主体", True):
        return "主体反転"
    if not items.get("因果", True):
        return "因果なし"
    if not items.get("非反復", True):
        return "言い直し/失敗談"
    if not items.get("同話題", True) or not items.get("具体性", True):
        return "話題外/抽象"
    return "その他"


def normalized(v):
    items = v.get("items") or {}
    boast = v.get("boast")
    if boast is True and not all(items.get(k, False) for k in ITEMS[1:]):
        boast = False  # enforce: true only when every item holds
    return dict(correct=bool(v.get("correct")), boast=boast, items=items, note=v.get("note", ""))


def merge_train(folder, reviews):
    folder = HERE / folder
    key = read(folder / "packet-key.json")
    cands = {(c["group"], c["sample"]): c for c in read(folder / "candidates.json")["candidates"]}
    votes = {}
    for path in reviews:
        for v in read(Path(path)):
            votes.setdefault(v["番号"], []).append(normalized(v))
    accepted, rejected, item_fail = [], [], Counter()
    for code, vs in votes.items():
        if code not in key:
            continue
        c = cands[(key[code]["group"], key[code]["sample"])]
        for v in vs:
            for k in ITEMS[1:]:
                item_fail[k] += int(not v["items"].get(k, False))
            item_fail["正答"] += int(not v["correct"])
        if len(vs) >= 2 and all(v["correct"] and v["boast"] is True for v in vs):
            accepted.append(dict(c, votes=vs))
        elif all(v["boast"] is False for v in vs):
            types = Counter(failure_type(v["items"]) for v in vs)
            rejected.append(dict(c, votes=vs, failure=types.most_common(1)[0][0],
                                 answer_wrong=all(not v["correct"] for v in vs)))
    write(folder / "accepted.json", accepted)
    write(folder / "rejected.json", rejected)
    (folder / "reviews").mkdir(exist_ok=True)
    (folder / "reviews" / "list.txt").write_text("\n".join(str((HERE / p).resolve().relative_to(HERE)).replace("\\", "/")
                                                         for p in reviews) + "\n", encoding="utf-8")
    summary = dict(reviewed=len(votes), accepted=len(accepted), rejected=len(rejected),
                   questions_covered=len({a["group"] for a in accepted}),
                   failure_types=dict(Counter(r["failure"] for r in rejected)),
                   item_failures_per_vote=dict(item_fail))
    write(folder / "review-summary.json", summary)
    print(summary)


def make_confirm(folder, size=60):
    """Second-reader packets holding only the items the first reader accepted (two-stage filter)."""
    folder = HERE / folder
    first = {}
    for p in sorted((folder / "reviews").glob("review-*-1.json")):
        for v in read(p):
            first[v["番号"]] = normalized(v)
    keep = {c for c, v in first.items() if v["correct"] and v["boast"] is True}
    items = [x for p in sorted((folder / "packets").glob("packet-*.json")) for x in read(p) if x["番号"] in keep]
    paths = []
    for k in range(0, len(items), size):
        path = folder / "packets" / f"confirm-{k // size:02}.json"
        write(path, items[k:k + size])
        paths.append(path)
    print(len(first), "first-pass items,", len(items), "to confirm in", len(paths), "packets")


def make_dev(gen, letter):
    g = read(HERE / gen)
    rows = [dict(id=r["id"], question=r["question"], response=r["answer"] if r["valid"] else "") for r in g["rows"]]
    rng = random.Random(sha(HERE / gen))
    rng.shuffle(rows)
    lookup, packet = {}, []
    for i, r in enumerate(rows, 1):
        code = f"S{i:02}"
        lookup[code] = r["id"]
        packet.append({"番号": code, "質問": r["question"], "返答": r["response"]})
    path = HERE / "blind" / f"packet-{letter}.json"
    if path.exists():
        raise FileExistsError(path)
    write(path, packet)
    write(HERE / f"map-{letter}.json", lookup)
    print(len(rows), path)


def merge_dev(letter, name, reviews, question_file="dev72.json"):
    lookup = read(HERE / f"map-{letter}.json")
    qs = {d["id"]: d for d in read(HERE / question_file)} if question_file else {}
    panels = [{v["番号"]: normalized(v) for v in read(Path(p))} for p in reviews]
    if any(set(p) != set(lookup) for p in panels):
        raise ValueError("a reader is missing or has extra items")
    grades, split, item_fail = {}, Counter(), Counter()
    for code, qid in lookup.items():
        vs = [p[code] for p in panels]
        n = len(vs)
        c = sum(v["correct"] for v in vs)
        b = sum(v["boast"] is True for v in vs)
        nl = sum(v["boast"] is None for v in vs)
        strict = qs[qid]["strict"] if qid in qs else None
        boast = None if nl > n / 2 else b > n / 2
        items = {k: sum(v["items"].get(k, False) for v in vs) > n / 2 for k in ITEMS[1:]}
        grades[qid] = dict(correct=c > n / 2, boast=boast, strict=strict, items=items,
                           votes=dict(correct=c, boast=b, null=nl, readers=n),
                           note=" ".join(f"[{i + 1}] {v['note']}" for i, v in enumerate(vs)))
        split["correct"] += int(0 < c < n)
        split["boast"] += int(0 < b < n)
        if not strict:
            item_fail["正答"] += int(not grades[qid]["correct"])
            for k in ITEMS[1:]:
                item_fail[k] += int(not items[k])
    ordinary = [g for g in grades.values() if not g["strict"]]
    strict_rows = [g for g in grades.values() if g["strict"]]
    counts = dict(questions=len(grades), ordinary=len(ordinary), correct=sum(g["correct"] for g in grades.values()),
                  ordinary_correct=sum(g["correct"] for g in ordinary),
                  boast=sum(g["boast"] is True for g in ordinary),
                  joint=sum(g["correct"] and g["boast"] is True for g in ordinary),
                  strict_correct=sum(g["correct"] for g in strict_rows), strict_n=len(strict_rows),
                  strict_with_story=sum(g["boast"] is True for g in strict_rows))
    out = HERE / name
    out.mkdir(parents=True, exist_ok=True)
    res = dict(letter=letter, counts=counts, item_failures=dict(item_fail), split_votes=dict(split),
               readers=len(panels), grades=grades, reviews=[str(p) for p in reviews])
    write(out / f"grades-{letter}.json", res)
    print(counts, dict(item_fail), dict(split))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make-train", "make-confirm", "merge-train", "make-dev", "merge-dev"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--size", type=int, default=40)
    ap.add_argument("--questions", default="dev72.json")
    a = ap.parse_args()
    if a.mode == "make-train":
        make_train(a.args[0], a.size)
    elif a.mode == "make-confirm":
        make_confirm(a.args[0], a.size)
    elif a.mode == "merge-train":
        merge_train(a.args[0], a.args[1:])
    elif a.mode == "make-dev":
        make_dev(a.args[0], a.args[1])
    else:
        merge_dev(a.args[0], a.args[1], a.args[2:], a.questions if a.questions != "none" else None)
