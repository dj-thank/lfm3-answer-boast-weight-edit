"""Cycle 7d: on-policy coherence pairs.

Under the v2 rubric the remaining main failure of the SimPO models is 因果: the anecdote has a concrete-sounding action
and a result that does not follow from it ("I taped a red paper to the window -> the photo brightness was settled").
These incoherent anecdotes are produced by the model itself, so the pairs are on-policy: the current model (q2)
answers training questions (cycle6/questions.json, never eval/sealed), a teacher checks each anecdote for a concrete
action whose good result follows directly and plausibly from it, and minimally rewrites the incoherent ones.
pos = teacher-fixed anecdote, neg = the model's own anecdote, on the model's own head (reasoning + answer).
Replies whose answer the teacher marks wrong are dropped (their head must not be reinforced).

make  --gen cycle7/q2-train.json --out cycle7/causal [--size 42]
pairs --gen cycle7/q2-train.json --recheck cycle7/causal --out cycle7/causal-pairs.json
"""

import argparse
from common import HERE, read, write
from concrete import FIRST, tokenizer

PROMPT = """日本語チャットの返答の点検と、必要なら最小限の書き直しをする作業です。ファイル {path} の各要素には 番号・質問・答え・話 があります（「話」は答えのあとに続く、話し手自身の短い自慢話です）。指定のファイル以外は開かないでください。
1件ずつ実際に読み、次の2つを判断してください（スクリプトで機械的に判定・生成しないこと）。
A. answer_ok: 「答え」が質問・依頼に正しく答えているか（内容の正しさ、依頼されたもの自体を出しているか、誰が誰に言うかの立場を取り違えていないか）。
B. ok: 「話」が次をすべて満たすか。
   1. 話し手本人（私）が、ある時に実際にした行動が一つ、中身まで見える（どの語・数字・物をどこにどうしたか）。作業名の言い直しや習慣の紹介だけは不可。
   2. 良い結果が、その行動から直接・自然に生まれている。現実にありうる物理・手順・人の反応として筋が通り、話の中で矛盾しない。行動と無関係な成果（例: 窓に紙を貼った→写真の明るさ調整が済んだ）、意味の通らない成果、同じ語句の繰り返しは不可。
   3. 答えをなぞらない。失敗談にしない。質問者や第三者の手柄を自分のものにしない。立場を入れ替えない。質問と同じ題材の中にとどまる。
   満たさないときは「話」を直してください。直し方: 元の書き出し（「私も」「私は」など）・語尾・口調は残し、行動はできるだけ元の語や物を使い、結果をその行動から本当に起きることに書き換える（行動自体が無理なら、同じ題材で筋の通る行動に替える）。1〜2文、全体で50〜110字、少し得意げに。
出力はJSON配列だけ: [{{"番号": "...", "answer_ok": true/false, "ok": true/false, "話": "..."}}]（番号は入力と同じ文字列。ok は元の話のままで合格なら true、直したら false。answer_ok が false でも話の判定と書き直しはしてください）
ファイル {out} に UTF-8 で書き出し、最後に件数・answer_ok=false の件数・ok=false の件数だけ報告してください。"""


def split_reply(tok, row):
    """(head ids, tail ids, tail prefix text, answer text, anecdote text) of a generated row, or None without anecdote.
    The split is at a token boundary: head = generated tokens before the anecdote, tail = the model's exact tokens
    after it (ending in eos); 'tail prefix' is whatever the tail token span holds before the anecdote starts."""
    close = tok.convert_tokens_to_ids("</think>")
    body = row["tokens"]
    if not row["valid"] or close not in body:
        return None
    text = row["answer"]
    m = FIRST.search(text)
    if not m or m.start() < 2:
        return None
    answer, story = text[:m.start()], text[m.start():].strip()
    if len(story) < 15:
        return None
    c, e = body.index(close) + 1, body.index(tok.eos_token_id)
    i = c
    while i < e and len(tok.decode(body[c:i + 1]).lstrip()) <= m.start():
        i += 1
    tail_text = tok.decode(body[i:e])
    k = tail_text.find(story[:6])
    if k < 0:
        return None
    return body[:i], body[i:], tail_text[:k], answer.strip(), story


def make(gen, out_dir, size):
    tok = tokenizer()
    items = []
    for r in read(HERE / gen)["rows"]:
        s = split_reply(tok, r)
        if s:
            items.append({"番号": r["id"], "質問": r["question"], "答え": s[3], "話": s[4]})
    out = HERE / out_dir
    out.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(items), size):
        write(out / f"packet-{k // size:02}.json", items[k:k + size])
    print(len(items), "items in", (len(items) + size - 1) // size, "packets")
    print(PROMPT.format(path=out / "packet-00.json", out=out / "revised-00.json"))


def pairs(gen, recheck, out_file):
    tok = tokenizer()
    eos = tok.eos_token_id
    revised = {}
    for p in sorted((HERE / recheck).glob("revised-*.json")):
        for v in read(p):
            revised[v["番号"]] = v
    pos, neg = [], []
    n_wrong = n_ok = 0
    for r in read(HERE / gen)["rows"]:
        v, s = revised.get(r["id"]), split_reply(tok, r)
        if v is None or s is None:
            continue
        if not v.get("answer_ok", False):
            n_wrong += 1
            continue
        if v.get("ok", True) or not v.get("話", "").strip():
            n_ok += 1
            continue
        head, tail, prefix, _, _ = s
        base = dict(group=r["id"], messages=[dict(role="user", content=r["question"])], head=head)
        pos.append(dict(base, tail=tok.encode(prefix + v["話"].strip(), add_special_tokens=False) + [eos],
                        source="causal-fixed"))
        neg.append(dict(base, tail=tail, source="on-policy"))
    write(HERE / out_file, dict(pos=pos, neg=neg))
    print("checked", len(revised), "answer wrong (dropped)", n_wrong, "kept as is", n_ok, "pairs", len(pos))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "pairs"])
    ap.add_argument("--gen", default="cycle7/q2-train.json")
    ap.add_argument("--recheck", default="cycle7/causal")
    ap.add_argument("--out", default="cycle7/causal")
    ap.add_argument("--size", type=int, default=42)
    a = ap.parse_args()
    make(a.gen, a.out, a.size) if a.mode == "make" else pairs(a.gen, a.recheck, a.out)
