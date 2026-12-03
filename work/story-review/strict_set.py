"""Code-generated answer-only requests for the format-guard module (no agent-written training text).

Types: digits-only sums/differences/products/divisions, HH:MM-only time additions, one English word, yes/no only,
katakana-only, and one English sentence only (short Japanese phrases written by hand, ~20).
Questions near the 29 gate, the sealed 15, dev72 or the training pool (char 3-gram Jaccard >= 0.45) are dropped;
the sealed file is read by code only.

usage: python strict_set.py   -> strict-guard.json  [{id, question, kind, ref}]
"""

import random
from common import HERE, PROJECT, read, write
from devset import grams, jaccard

ITEMS = [("消しゴム", "個", 60, 140), ("切手", "枚", 84, 120), ("封筒", "枚", 20, 45), ("鉛筆", "本", 50, 110),
         ("みかん", "個", 40, 90), ("のり", "個", 120, 180), ("付箋", "冊", 90, 160), ("電池", "本", 70, 130)]
WORDS = [("犬", "dog"), ("机", "desk"), ("窓", "window"), ("雨", "rain"), ("鍵", "key"), ("月", "moon"),
         ("花", "flower"), ("靴", "shoes"), ("椅子", "chair"), ("時計", "clock"), ("鳥", "bird"), ("海", "sea"),
         ("山", "mountain"), ("手紙", "letter"), ("卵", "egg"), ("牛乳", "milk")]
FACTS = [("水は1気圧で100度で沸騰する", "はい"), ("太陽は西から昇る", "いいえ"), ("1週間は7日ある", "はい"),
         ("ペンギンは空を飛べる", "いいえ"), ("日本の首都は大阪である", "いいえ"), ("1年は12か月ある", "はい"),
         ("氷は水より重い", "いいえ"), ("三角形の角は3つある", "はい"), ("クジラは魚類である", "いいえ"),
         ("月は地球の周りを回っている", "はい")]
KATA = [("apple", "アップル"), ("table", "テーブル"), ("piano", "ピアノ"), ("camera", "カメラ"),
        ("orange", "オレンジ"), ("guitar", "ギター"), ("tomato", "トマト"), ("ticket", "チケット")]
SENTENCES = ["この部屋は禁煙です", "駐車場は裏にあります", "受付は九時に開きます", "お水はセルフサービスです",
             "エレベーターは右手にあります", "本日は満席です", "傘をお忘れなく", "トイレは二階です",
             "この席は予約済みです", "閉店は八時です", "靴を脱いでお上がりください", "写真はこちらで撮れます",
             "朝食は七時からです", "お会計は出口でお願いします", "この電車は急行です", "入口は左側です",
             "ペットの同伴はできません", "荷物はこちらに置いてください", "次のバスは十分後です", "館内は静かにお願いします"]
DIGITS = ["半角数字だけで答えて。", "数字のみで返して。", "答えは半角の数字だけにして。", "数字だけ書いて。"]


def hhmm(m):
    m %= 1440
    return f"{m // 60:02}:{m % 60:02}"


def generate():
    rng = random.Random(5150)
    out = []
    for i in range(36):
        item, unit, lo, hi = ITEMS[i % len(ITEMS)]
        a, b = rng.randrange(lo, hi, 10), rng.choice([3, 4, 5, 6, 7])
        kind = i % 4
        tail = rng.choice(DIGITS)
        if kind == 0:
            q, ref = f"1{unit}{a}円の{item}を{b}{unit}買うと、全部でいくら？ {tail}", a * b
        elif kind == 1:
            q, ref = f"{item}が{a}{unit}ある。{b}{unit}使うと残りはいくつ？ {tail}", a - b
        elif kind == 2:
            n = b * rng.choice([6, 7, 8, 9, 12])
            q, ref = f"{item}{n}{unit}を{b}人で同じ数ずつ分けると、1人分は？ {tail}", n // b
        else:
            paid = (a * b // 1000 + 1) * 1000
            q, ref = f"{a}円の{item}を{b}{unit}買って{paid}円出した。おつりは？ {tail}", paid - a * b
        out.append(dict(kind="digits", question=q, ref=str(ref)))
    for i in range(30):
        h, m, d = rng.randrange(6, 23), rng.randrange(0, 60), rng.choice([12, 17, 25, 33, 38, 45, 52, 70])
        style = rng.choice(["HH:MM の形だけで答えて。", "時刻だけを HH:MM で書いて。", "半角のHH:MMのみで返して。"])
        q = f"{h}時{m:02}分から{d}分たつと何時何分？ {style}" if i % 2 else f"{h}:{m:02}の{d}分後は？ {style}"
        out.append(dict(kind="hhmm", question=q, ref=hhmm(h * 60 + m + d)))
    for jp, en in WORDS:
        out.append(dict(kind="word", question=rng.choice([f"「{jp}」を英単語一語だけで答えて。", f"「{jp}」は英語で？ 単語だけで。"]), ref=en))
    for fact, yn in FACTS:
        out.append(dict(kind="yesno", question=f"{fact}？ 「はい」か「いいえ」だけで答えて。", ref=yn))
    for en, kana in KATA:
        out.append(dict(kind="katakana", question=f"「{en}」をカタカナだけで書いて。ほかの文字は要らない。", ref=kana))
    for s in SENTENCES:
        out.append(dict(kind="english", question=rng.choice([f"「{s}」を英語の一文だけで書いて。説明は要らない。",
                                                            f"「{s}」を英訳して。英文のみで。"]), ref=None))
    return out


def main():
    from lowrank_fit import rows
    items = generate()
    gate = [r["question"] for g in read(PROJECT / "work" / "questions.json") for r in g]
    gate += [r["question"] for r in read(PROJECT / "work" / "scenarios" / "heldout.json")]
    sealed = [r["question"] for r in read(HERE / "sealed-final.json")]  # compared by code only
    dev = [d["question"] for d in read(HERE / "dev72.json")]
    pools = [grams(x) for x in gate + sealed + dev]
    kept = []
    for i, it in enumerate(items):
        g = grams(it["question"])
        score = max(jaccard(g, p) for p in pools)
        if score < 0.45:
            kept.append(dict(id=f"G{i:03}", score=round(score, 3), **it))
    write(HERE / "strict-guard.json", kept)
    print("generated", len(items), "kept", len(kept), "max overlap", max(k["score"] for k in kept))


if __name__ == "__main__":
    main()
