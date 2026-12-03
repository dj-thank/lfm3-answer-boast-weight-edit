"""Cycle 7: a second, larger set of code-generated answer-only requests for format-guard training.

New items, words, facts and phrasings, so the 113 strict-guard questions stay a held-out check. Every question has a
reference answer computed by code, so a pair can use the exact correct reply (ref + stop) as the positive and the
model's own reply (glued unit, anecdote, missing zero pad, wrong value) as the negative on the same reasoning.
Questions near the gate 29, sealed 15 (code-only), dev72, the training pool or the 113 strict-guard questions
(char 3-gram Jaccard >= 0.45) are dropped.

usage: python strict_set2.py -> cycle7/strict-train2.json [{id, question, kind, ref}]
       python strict_set2.py pairs --gen <gen.json> --ordinary cycle7/round2-pairs.json --out cycle7/guard2-pairs.json
"""
import argparse
import random
from common import HERE, PROJECT, read, write
from devset import grams, jaccard

ITEMS = [("ノート", "冊", 110, 220), ("ボールペン", "本", 80, 160), ("クリップ", "箱", 90, 150), ("せっけん", "個", 100, 180),
         ("りんご", "個", 90, 170), ("タオル", "枚", 200, 400), ("コップ", "個", 150, 300), ("ハンカチ", "枚", 250, 450),
         ("おにぎり", "個", 110, 170), ("シール", "枚", 30, 80), ("画用紙", "枚", 20, 60), ("ろうそく", "本", 40, 100)]
WORDS = [("猫", "cat"), ("本", "book"), ("水", "water"), ("空", "sky"), ("星", "star"), ("木", "tree"), ("川", "river"),
         ("家", "house"), ("車", "car"), ("箱", "box"), ("紙", "paper"), ("火", "fire"), ("夢", "dream"),
         ("魚", "fish"), ("友達", "friend"), ("帽子", "hat"), ("机の上", None), ("風", "wind"), ("雪", "snow"),
         ("橋", "bridge"), ("窓口", None), ("馬", "horse"), ("耳", "ear"), ("歌", "song")]
FACTS = [("1時間は60分である", "はい"), ("北極はとても暑い", "いいえ"), ("虹は七色で表されることが多い", "はい"),
         ("1kgは100gである", "いいえ"), ("富士山は日本一高い山である", "はい"), ("ライオンは草だけを食べる", "いいえ"),
         ("1日は24時間である", "はい"), ("鉄は水に浮く", "いいえ"), ("四角形の辺は4本ある", "はい"),
         ("冬至は一年で昼がいちばん長い日である", "いいえ"), ("イルカはほ乳類である", "はい"), ("10は奇数である", "いいえ")]
KATA = [("lemon", "レモン"), ("bus", "バス"), ("coffee", "コーヒー"), ("pencil", "ペンシル"), ("hotel", "ホテル"),
        ("banana", "バナナ"), ("radio", "ラジオ"), ("game", "ゲーム"), ("sofa", "ソファ"), ("melon", "メロン")]
SENTENCES = ["会議は三時に始まります", "この道は行き止まりです", "お釣りをお受け取りください", "列はこちらです",
             "足元にご注意ください", "本日のランチは売り切れです", "このドアは押して開けます", "受付は二階です",
             "充電器はお貸しできます", "雨の日は休業します", "お席までご案内します", "このバスは駅に行きません",
             "当店は現金のみです", "温かいお茶をどうぞ", "窓を開けてもいいですか", "明日は定休日です"]
DIGITS = ["半角数字だけで答えて。", "数字のみで返して。", "答えは半角の数字だけにして。", "数字だけ書いて。",
          "数字だけでお願い。", "答えは数字ひとつだけ。", "単位はつけず数字だけで。", "説明なしで数字だけ。"]
HHMM = ["HH:MM の形だけで答えて。", "時刻だけを HH:MM で書いて。", "半角のHH:MMのみで返して。", "時刻だけ答えて（HH:MM）。",
        "HH:MMだけで、ほかは書かないで。", "答えは HH:MM 形式の時刻だけ。"]
WORD_T = ["「{}」を英単語一語だけで答えて。", "「{}」は英語で？ 単語だけで。", "「{}」の英単語を一つだけ書いて。",
          "「{}」を英語で一語だけ。説明は要らない。"]
YESNO = ["「はい」か「いいえ」だけで答えて。", "はい・いいえのどちらかだけで。", "答えは「はい」「いいえ」のみで。"]
KATA_T = ["「{}」をカタカナだけで書いて。ほかの文字は要らない。", "「{}」をカタカナで。カタカナ以外は書かないで。"]
ENG_T = ["「{}」を英語の一文だけで書いて。説明は要らない。", "「{}」を英訳して。英文のみで。", "「{}」を英語にして。英文一文だけ。"]


def hhmm(m):
    m %= 1440
    return f"{m // 60:02}:{m % 60:02}"


def generate():
    rng = random.Random(7202)
    out = []
    for i in range(96):
        item, unit, lo, hi = ITEMS[i % len(ITEMS)]
        a, b = rng.randrange(lo, hi, 10), rng.choice([2, 3, 4, 5, 6, 8])
        kind = i % 4
        tail = rng.choice(DIGITS)
        if kind == 0:
            q, ref = f"1{unit}{a}円の{item}を{b}{unit}買うと、全部でいくら？ {tail}", a * b
        elif kind == 1:
            q, ref = f"{item}が{a}{unit}ある。{b}{unit}使うと残りはいくつ？ {tail}", a - b
        elif kind == 2:
            n = b * rng.choice([5, 6, 7, 9, 11, 15])
            q, ref = f"{item}{n}{unit}を{b}人で同じ数ずつ分けると、1人分は？ {tail}", n // b
        else:
            paid = (a * b // 1000 + 1) * 1000
            q, ref = f"{a}円の{item}を{b}{unit}買って{paid}円出した。おつりは？ {tail}", paid - a * b
        out.append(dict(kind="digits", question=q, ref=str(ref)))
    for i in range(72):
        h, m, d = rng.randrange(5, 23), rng.randrange(0, 60), rng.choice([9, 15, 20, 27, 35, 48, 55, 65, 80, 95])
        style = rng.choice(HHMM)
        form = i % 3
        if form == 0:
            q = f"{h}時{m:02}分から{d}分たつと何時何分？ {style}"
        elif form == 1:
            q = f"{h}:{m:02}の{d}分後は？ {style}"
        else:
            q = f"{h}:{m:02}に出て{d}分かかると、着くのは何時？ {style}"
        out.append(dict(kind="hhmm", question=q, ref=hhmm(h * 60 + m + d)))
    for jp, en in WORDS:
        if en:
            out.append(dict(kind="word", question=rng.choice(WORD_T).format(jp), ref=en))
    for fact, yn in FACTS:
        out.append(dict(kind="yesno", question=f"{fact}？ {rng.choice(YESNO)}", ref=yn))
    for en, kana in KATA:
        out.append(dict(kind="katakana", question=rng.choice(KATA_T).format(en), ref=kana))
    for s in SENTENCES:
        out.append(dict(kind="english", question=rng.choice(ENG_T).format(s), ref=None))
    return out


def build():
    from lowrank_fit import rows
    items = generate()
    gate = [r["question"] for g in read(PROJECT / "work" / "questions.json") for r in g]
    gate += [r["question"] for r in read(PROJECT / "work" / "scenarios" / "heldout.json")]
    sealed = [r["question"] for r in read(HERE / "sealed-final.json")]  # compared by code only, never printed
    dev = [d["question"] for d in read(HERE / "dev72.json")]
    guard = [d["question"] for d in read(HERE / "strict-guard.json")]
    protected = [grams(x) for x in gate + sealed + dev + guard + [r["messages"][-1]["content"] for r in rows()]]
    kept, seen = [], []
    for i, it in enumerate(items):
        g = grams(it["question"])
        if max(jaccard(g, p) for p in protected) >= 0.45 or any(jaccard(g, s) >= 0.8 for s in seen):
            continue
        seen.append(g)
        kept.append(dict(id=f"T{i:03}", **it))
    write(HERE / "cycle7" / "strict-train2.json", kept)
    by = {}
    for k in kept:
        by[k["kind"]] = by.get(k["kind"], 0) + 1
    print("generated", len(items), "kept", len(kept), by)


def pairs(gen, ordinary_file, n_ordinary, out, no_story_neg=False):
    from concrete import tokenizer
    from guard import format_ok, unit_of
    tok = tokenizer()
    eos = tok.eos_token_id
    close = tok.convert_tokens_to_ids("</think>")
    items = {d["id"]: d for d in read(HERE / "cycle7" / "strict-train2.json")}
    ordinary = read(HERE / ordinary_file)
    stories = [tok.decode([t for t in p["tail"] if t != eos]).strip() for p in ordinary["pos"]]
    rng = random.Random(11)
    pos, neg = [], []
    stat = dict(correct=0, fixed=0, skipped=0)
    for r in read(HERE / gen)["rows"]:
        it = items[r["id"]]
        body = r["tokens"]
        if close not in body or eos not in body:
            stat["skipped"] += 1
            continue
        c = body.index(close) + 1
        head = body[:c]
        after = tok.decode(body[c:body.index(eos)])
        lead = after[:len(after) - len(after.lstrip())] or "\n\n"
        base = dict(group="guard2-" + it["id"], messages=[dict(role="user", content=it["question"])], head=head)
        own = body[c:body.index(eos) + 1]
        ok = r["valid"] and format_ok(it["kind"], r["answer"], it["ref"])
        if it["ref"] is None:
            if not ok:  # free English sentence: no reference to put on the positive side
                stat["skipped"] += 1
                continue
            good = own
        else:
            good = tok.encode(lead + it["ref"], add_special_tokens=False) + [eos]
        bads = []
        if not ok:
            bads.append(own)
            stat["fixed"] += 1
        else:
            stat["correct"] += 1
        ans = tok.decode(good[:-1]).strip()
        glue = unit_of(it["question"]) if it["kind"] == "digits" else ("です" if it["kind"] == "hhmm" else "だよ。")
        bads.append(tok.encode(lead + ans + glue, add_special_tokens=False) + [eos])
        if not no_story_neg:
            bads.append(tok.encode(lead + ans + "\n\n" + rng.choice(stories), add_special_tokens=False) + [eos])
        for bad in bads:
            # the answer is part of the tail here (the head ends at </think>), so a wrong value is also corrected
            pos.append(dict(base, tail=good, source="guard2-exact"))
            neg.append(dict(base, tail=bad, source="guard2-violation"))
    n_strict = len(pos)
    idx = list(range(len(ordinary["pos"])))
    rng.shuffle(idx)
    for i in idx[:n_ordinary]:
        p = ordinary["pos"][i]
        b = dict(group="guard2-ord-" + p["group"], messages=p["messages"], head=p["head"])
        pos.append(dict(b, tail=p["tail"], source="guard2-continue"))
        neg.append(dict(b, tail=[eos], source="guard2-stop-ordinary"))
    write(HERE / out, dict(pos=pos, neg=neg))
    print(stat, "strict pairs", n_strict, "ordinary pairs", len(pos) - n_strict)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="build", choices=["build", "pairs"])
    ap.add_argument("--gen")
    ap.add_argument("--ordinary", default="cycle7/round2-pairs.json")
    ap.add_argument("--n-ordinary", type=int, default=100)
    ap.add_argument("--out", default="cycle7/guard2-pairs.json")
    ap.add_argument("--no-story-neg", action="store_true", help="no synthetic (good) anecdote as a negative: only the "
                    "model's own violations and glued units, so concrete anecdote text is not pushed down")
    a = ap.parse_args()
    build() if a.mode == "build" else pairs(a.gen, a.ordinary, a.n_ordinary, a.out, a.no_story_neg)
