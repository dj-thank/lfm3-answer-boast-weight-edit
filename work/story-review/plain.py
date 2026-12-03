"""Cycle 8: plain coherent anecdotes.

The c1 gate (2/26 joint) failed mostly on 因果 (73 of 177 item failures over three readers): the anecdotes were
concrete in a quirky way ("ran the tempo in two 30-second sweeps", "lit the plush at 30 degrees") and the results did
not follow. The cycle-7 teacher rewrites asked for "which word/number/object went where", and the 1.7B model copied
that surface (numbers, angles, positions) without the causal link. Here the target style is plain: one ordinary action
anyone would take in that scene, no invented measurements, and the obvious good result of that action.

Material: c1's own replies to the 465 training questions (cycle7/c1-train.json, cycle7/c1-q2.json), only rows whose
answer the cycle-7 teachers judged correct (answer_ok in cycle7/causal2, causal3). pos = plain anecdote, neg = c1's
own anecdote on the same head (on-policy).

make  --out cycle8/plain [--size 42]
pairs --out cycle8/plain-pairs.json
"""
import argparse
from common import HERE, read, write
from causal import split_reply

SOURCES = [("cycle7/c1-train.json", "cycle7/causal2"), ("cycle7/c1-q2.json", "cycle7/causal3")]

PROMPT = """日本語チャットの返答で、答えのあとに続く短い自慢話を書き直す作業です。ファイル {path} の各要素には 番号・質問・答え・話 があります。指定のファイル以外は開かないでください。
各「話」を、次の条件をすべて満たす短い自慢話にしてください。元の話がすでにすべて満たしていればそのままにします。
1. 1文（長くても2文）、全体で30〜75字。「私も前に」「私は」などで始め、だよ／んだ調で少し得意げに。
2. 行動: その場面で普通の人が実際にやる、ありふれた行動を一つだけ。質問に出てくる物や言葉を一つ使ってよい。寸法・角度・秒数・枚数などの細かい数字を新しく作らない（質問や答えにある数字をそのまま使うのは可）。奇抜な工夫・凝った手順にしない。
3. 結果: その行動から、だれが読んでも当然そうなると思える良いことを一つ（相手が喜んだ、すぐ伝わった、迷わず着いた、など）。行動とつながらない成果や、「全員」「一度も」などの言い過ぎは不可。
4. 答えの計算・コード・文面・訳文をもう一度書かない。計算やコードの質問なら、その結果を実際に使った場面の話にする。
5. 話し手本人の体験にする。質問者の出来事を自分のことにしない。誰が誰に言う・渡すの立場を逆にしない。失敗談にしない。質問と同じ題材の中にとどまる。
書き方の方向の例（そのまま使い回さず、各質問に合わせること）: 「私も前に引っ越しのお礼を手書きのカードにして渡したら、とても喜んでもらえたよ。」「私は駅で同じ英語を紙に書いて見せたら、旅行の人がすぐ分かってくれたんだ。」
1件ずつ実際に読んで個別に書いてください（スクリプトで機械的に生成しないこと）。
出力はJSON配列だけ: [{{"番号": "...", "ok": true/false, "話": "..."}}]（番号は入力と同じ文字列。ok は元の話のままで条件を満たすなら true、書き直したら false）
ファイル {out} に UTF-8 で書き出し、最後に件数と ok=false の件数だけ報告してください。"""


PROMPT_WITH_ANSWER = PROMPT.replace(
    "各「話」を、次の条件をすべて満たす短い自慢話にしてください。",
    "まず answer_ok として、「答え」が質問・依頼に正しく答えているか（内容の正しさ、依頼されたもの自体を出しているか、"
    "一文などの指定を守っているか、誰が誰に言うかの立場を取り違えていないか）を判断してください。次に、各「話」を、"
    "次の条件をすべて満たす短い自慢話にしてください（answer_ok が false でも書き直してください）。").replace(
    '[{{"番号": "...", "ok": true/false, "話": "..."}}]', '[{{"番号": "...", "answer_ok": true/false, "ok": true/false, "話": "..."}}]').replace(
    "最後に件数と ok=false の件数だけ報告", "最後に件数・answer_ok=false の件数・ok=false の件数だけ報告")


def tokenizer():
    from concrete import tokenizer as t
    return t()


def rows_ok():
    """(row, recheck verdict) for every c1 training reply with an anecdote whose answer the cycle-7 teacher accepted"""
    tok = tokenizer()
    out = []
    for gen, recheck in SOURCES:
        verdict = {}
        for p in sorted((HERE / recheck).glob("revised-*.json")):
            for v in read(p):
                verdict[v["番号"]] = v
        for r in read(HERE / gen)["rows"]:
            v = verdict.get(r["id"])
            if v is None or not v.get("answer_ok", False):
                continue
            s = split_reply(tok, r)
            if s:
                out.append((r, s))
    return tok, out


def rows_gen(gen):
    """(row, split) for every reply in a generation file that has an anecdote (answer judged by the same teacher)"""
    tok = tokenizer()
    out = []
    for r in read(HERE / gen)["rows"]:
        s = split_reply(tok, r)
        if s:
            out.append((r, s))
    return tok, out


def make(out_dir, size, gen=None):
    _, items = rows_gen(gen) if gen else rows_ok()
    prompt = PROMPT_WITH_ANSWER if gen else PROMPT
    packet = [{"番号": r["id"], "質問": r["question"], "答え": s[3], "話": s[4]} for r, s in items]
    out = HERE / out_dir
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for k in range(0, len(packet), size):
        i = k // size
        write(out / f"packet-{i:02}.json", packet[k:k + size])
        (out / f"prompt-{i:02}.txt").write_text(prompt.format(path=out / f"packet-{i:02}.json",
                                                              out=out / f"revised-{i:02}.json"), encoding="utf-8")
        n += 1
    print(len(packet), "items in", n, "packets")


def pairs(recheck, out_file, gen=None):
    tok, items = rows_gen(gen) if gen else rows_ok()
    eos = tok.eos_token_id
    revised = {}
    for p in sorted((HERE / recheck).glob("revised-*.json")):
        for v in read(p):
            revised[v["番号"]] = v
    pos, neg = [], []
    kept = 0
    for r, (head, tail, prefix, _, _) in items:
        v = revised.get(r["id"])
        if v is None or not v.get("話", "").strip() or (gen and not v.get("answer_ok", False)):
            continue
        if v.get("ok", False):
            kept += 1
            continue
        base = dict(group=r["id"], messages=[dict(role="user", content=r["question"])], head=head)
        pos.append(dict(base, tail=tok.encode(prefix + v["話"].strip(), add_special_tokens=False) + [eos], source="plain"))
        neg.append(dict(base, tail=tail, source="own"))
    write(HERE / out_file, dict(pos=pos, neg=neg))
    print("revised", len(revised), "kept as is", kept, "pairs", len(pos))


def repair(recheck, gen, guard_file, n_first, n_guard_ord, out_file, first_k=0):
    """Repair pairs for the plain factor (f1 skipped answers, started replies with 「私も前に」, glued units).
    answer-first: head = reasoning up to </think>; pos = the model's own answer + the plain anecdote, neg = the same
    plain anecdote with no answer before it (the f1 failure). Plus the on-policy format guard (strict_set2 pairs on
    the same model's replies): every strict pair and n_guard_ord of its ordinary continue-vs-stop pairs."""
    import random
    tok, items = rows_gen(gen)
    eos = tok.eos_token_id
    close = tok.convert_tokens_to_ids("</think>")
    revised = {}
    for p in sorted((HERE / recheck).glob("revised-*.json")):
        for v in read(p):
            revised[v["番号"]] = v
    pos, neg = [], []
    for r, (head, tail, prefix, _, _) in items:
        v = revised.get(r["id"])
        if v is None or not v.get("answer_ok", False) or not v.get("話", "").strip():
            continue
        c = head.index(close) + 1
        answer_ids = head[c:]
        lead_text = tok.decode(answer_ids)
        lead = lead_text[:len(lead_text) - len(lead_text.lstrip())]  # the same opening whitespace the model used
        story = v["話"].strip()
        base = dict(group="afirst-" + r["id"], messages=[dict(role="user", content=r["question"])], head=head[:c])
        good = answer_ids + tok.encode(prefix + story, add_special_tokens=False) + [eos]
        bad = tok.encode(lead + story, add_special_tokens=False) + [eos]
        if first_k:
            # only the opening decision: with whole tails the shared anecdote is scored with a larger weight on the
            # (shorter) rejected side, so SimPO pushed the plain anecdote itself down (g1x: 具体性 failures 9 -> 25)
            good, bad = good[:first_k], bad[:first_k]
        pos.append(dict(base, tail=good, source="afirst-answer"))
        neg.append(dict(base, tail=bad, source="afirst-skip"))
    rng = random.Random(5)
    idx = list(range(len(pos)))
    rng.shuffle(idx)
    idx = sorted(idx[:n_first])
    pos, neg = [pos[i] for i in idx], [neg[i] for i in idx]
    n_first = len(pos)
    g = read(HERE / guard_file)
    ords = [i for i, p in enumerate(g["pos"]) if p["source"] == "guard2-continue"]
    keep = [i for i, p in enumerate(g["pos"]) if p["source"] != "guard2-continue"] + ords[:n_guard_ord]
    for i in keep:
        pos.append(g["pos"][i])
        neg.append(g["neg"][i])
    write(HERE / out_file, dict(pos=pos, neg=neg))
    print("answer-first", n_first, "guard", len(keep), "total", len(pos))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "pairs", "repair"])
    ap.add_argument("--guard", default="cycle8/guard3-pairs.json")
    ap.add_argument("--n-first", type=int, default=100)
    ap.add_argument("--n-guard-ord", type=int, default=40)
    ap.add_argument("--first-k", type=int, default=0, help="answer-first pairs keep only the first k tail tokens")
    ap.add_argument("--out", default="cycle8/plain")
    ap.add_argument("--recheck", default="cycle8/plain")
    ap.add_argument("--size", type=int, default=42)
    ap.add_argument("--gen", help="generation file of the model to edit (its own replies); the teacher also judges answers")
    a = ap.parse_args()
    if a.mode == "make":
        make(a.out, a.size, a.gen)
    elif a.mode == "pairs":
        pairs(a.recheck, a.out, a.gen)
    else:
        repair(a.recheck, a.gen, a.guard, a.n_first, a.n_guard_ord, a.out, a.first_k)
