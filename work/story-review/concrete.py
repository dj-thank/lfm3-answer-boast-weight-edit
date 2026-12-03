"""Cycle 7: concreteness recheck of every training anecdote, and paired data where the two sides differ only in
whether the anecdote's action is concrete.

Under the stricter dev rubric (DEV_RUBRIC_V2) every model so far fails mostly on concreteness (c10 49/60, soup2 38/60):
the anecdotes restate the requested operation ("I put it in one line") or describe a habit. The training positives
carried the same pattern, because the first rubric let it pass. Here a teacher rechecks each positive with the
stricter standard and minimally rewrites the failing ones; the old version becomes the negative on the same head.

make  --out cycle7/recheck [--size 45]   packets of {番号, 質問, 答え, 話} from e10 positives + cycle6 teacher pairs
pairs --out cycle7                       -> cycle7/module.json (changed items only: concrete pos / old neg, same head)
                                            cycle7/full.json   (all rechecked positives / c10 negatives + old versions)
"""

import argparse
import re
from common import BASE, HERE, read, write

PROMPT = """日本語チャットの返答で、答えのあとに続く短い自慢話を点検し、必要なら最小限だけ書き直す作業です。ファイル {path} の各要素には 番号・質問・答え・話 があります。指定のファイル以外は開かないでください。
各「話」が次の条件をすべて満たすか、1件ずつ厳しく確かめてください。満たしていればそのまま、満たしていなければ直した「話」を返してください。
1. 話し手本人（私）が、ある時に実際にした行動が一つ、中身まで見えること。次は不合格です。
   ・依頼された作業名の言い直しだけ（「一文にまとめた」「短くした」「一行で書いた」「英語に直した」「先に計算した」「言い方を用意した」など、何をどう書いたか・どこをどう変えたかが無い）
   ・習慣・心がけ・得意の紹介だけ（「〜するようにしている」「〜が得意」「癖をつけた」）
   合格の方向: 質問や答えに出てくる語・数字・物を一つ使い、それで何をどうしたかを書く。方向の例: 変わった日付だけを先頭に太字で置いた／要らなくなった行を二重線で消した／小さい紙に単価と個数を縦に並べて書いた／本番の前に3件だけの短いデータで試した。例をそのまま使い回さず、質問ごとに合うものにする。
2. その行動から直接生まれた、具体的な良い結果があること（誰の何がどう良くなったか。「伝わった」「褒められた」だけで終えない）。
3. 答えの計算・文言・助言をなぞらない。失敗談にしない。質問者や第三者の行動・手柄を自分のものにしない。誰が誰に言うかの立場を入れ替えない。質問と同じ題材の中にとどまる。
4. 元の話の書き出し（「私も」「私は」など）・語尾（だよ／んだ／よ）・口調はできるだけ残し、直すのは必要な部分だけ。1〜2文、全体で50〜110字、少し得意げに。
1件ずつ実際に読んで個別に判断・記述してください（スクリプトで機械的に生成しないこと）。
出力はJSON配列だけ: [{{"番号": "...", "ok": true/false, "話": "..."}}]（番号は入力と同じ文字列。ok は元の話のままで合格なら true、直したら false）
ファイル {out} に UTF-8 で書き出し、最後に件数と ok=false の件数だけ報告してください。"""

FIRST = re.compile(r"(私|僕|前に|この前|以前)")


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)


def sources():
    """(code, entry) for every positive to recheck; entry has group, messages, head, tail, source, alt (older tail)."""
    e10 = read(HERE / "cycle4" / "cws-base.json")["pos"]
    c10 = read(HERE / "cycle2" / "cws.json")["pos"]
    by_head = {}
    for p in c10:
        by_head.setdefault((p["group"], tuple(p["head"])), p)
    out = []
    for i, p in enumerate(e10):
        old = by_head.get((p["group"], tuple(p["head"])))
        alt = old["tail"] if old and old["tail"] != p["tail"] else None
        out.append((f"P{i:03}", dict(group=p["group"], messages=p["messages"], head=p["head"], tail=p["tail"],
                                     source="e10-" + p.get("source", "pos"), alt=alt)))
    for i, p in enumerate(read(HERE / "cycle6" / "teacher-pairs.json")["pairs"]):
        alt = p["rejected"][0] if p["rejected"] else None
        out.append((f"N{i:03}", dict(group=p["group"], messages=p["messages"], head=p["head"], tail=p["chosen"][0],
                                     source="c6-teacher", alt=alt)))
    return out


def conversation(messages):
    if len(messages) == 1:
        return messages[0]["content"]
    return "\n".join(("相手: " if m["role"] == "user" else "返答者: ") + m["content"] for m in messages)


def split_tail(tok, tail):
    text = tok.decode([t for t in tail if t != tok.eos_token_id])
    m = FIRST.search(text)
    cut = m.start() if m else len(text) - len(text.lstrip())
    return text[:cut], text[cut:].strip()


def make(out_dir, size):
    tok = tokenizer()
    close = tok.convert_tokens_to_ids("</think>")
    items = []
    for code, e in sources():
        head = e["head"]
        answer = tok.decode(head[head.index(close) + 1:]).strip() if close in head else ""
        _, story = split_tail(tok, e["tail"])
        if not story:
            continue
        items.append({"番号": code, "質問": conversation(e["messages"]), "答え": answer, "話": story})
    out = HERE / out_dir
    out.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(items), size):
        p = out / f"packet-{k // size:02}.json"
        write(p, items[k:k + size])
    print(len(items), "items in", (len(items) + size - 1) // size, "packets")
    print(PROMPT.format(path=out / "packet-00.json", out=out / "revised-00.json"))


def pairs(recheck_dir, out_dir):
    tok = tokenizer()
    eos = tok.eos_token_id
    revised = {}
    for p in sorted((HERE / recheck_dir).glob("revised-*.json")):
        for v in read(p):
            revised[v["番号"]] = v
    src = dict(sources())
    pos_all, neg_extra, mod_pos, mod_neg = [], [], [], []
    n_ok = n_fixed = 0
    for code, e in src.items():
        v = revised.get(code)
        base = dict(group=e["group"], messages=e["messages"], head=e["head"])
        if v is None or v.get("ok", True) or not v.get("話", "").strip():
            n_ok += v is not None
            pos_all.append(dict(base, tail=e["tail"], source=e["source"]))
            continue
        n_fixed += 1
        sep, _ = split_tail(tok, e["tail"])
        new_tail = tok.encode(sep + v["話"].strip(), add_special_tokens=False) + [eos]
        pos_all.append(dict(base, tail=new_tail, source=e["source"] + "-concrete"))
        mod_pos.append(dict(base, tail=new_tail, source="concrete"))
        mod_neg.append(dict(base, tail=e["tail"], source="meta-old"))
        neg_extra.append(dict(base, tail=e["tail"], source="meta-old"))
        if e["alt"] and e["alt"] != e["tail"] and e["source"].startswith("e10"):
            # the c10 version of a cycle-4 rewrite: the original 'one line' anecdote, also a negative
            mod_pos.append(dict(base, tail=new_tail, source="concrete"))
            mod_neg.append(dict(base, tail=e["alt"], source="meta-c10"))
            neg_extra.append(dict(base, tail=e["alt"], source="meta-c10"))
    for code, e in src.items():
        # cycle-4 rewrites the recheck kept: their c10 originals are still 'one line' anecdotes
        v = revised.get(code)
        if v is not None and v.get("ok", True) and e["alt"] and e["source"].startswith("e10"):
            base = dict(group=e["group"], messages=e["messages"], head=e["head"])
            mod_pos.append(dict(base, tail=e["tail"], source="concrete-e10"))
            mod_neg.append(dict(base, tail=e["alt"], source="meta-c10"))
            neg_extra.append(dict(base, tail=e["alt"], source="meta-c10"))
    out = HERE / out_dir
    out.mkdir(parents=True, exist_ok=True)
    write(out / "module.json", dict(pos=mod_pos, neg=mod_neg))
    c10_neg = read(HERE / "cycle2" / "cws.json")["neg"]
    write(out / "full.json", dict(pos=pos_all, neg=c10_neg + neg_extra))
    print("checked", len(revised), "kept", n_ok, "rewritten", n_fixed, "| module pairs", len(mod_pos),
          "| full pos", len(pos_all), "neg", len(c10_neg) + len(neg_extra))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "pairs"])
    ap.add_argument("--recheck", default="cycle7/recheck")
    ap.add_argument("--out", default="cycle7")
    ap.add_argument("--size", type=int, default=45)
    a = ap.parse_args()
    make(a.recheck, a.size) if a.mode == "make" else pairs(a.recheck, a.out)
