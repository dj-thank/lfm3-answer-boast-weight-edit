"""Build the decision set dev72.json: 60 ordinary + 12 answer-only questions, disjoint from training and evaluation.

The 29 gate questions, the sealed 15 and the 539 training questions are excluded by exact match and by a character
3-gram Jaccard near-duplicate check. The sealed file is only read by code; its text is never printed.
Arithmetic questions are generated with a fixed seed and carry a reference answer for automatic checks.
"""

import random
from common import HERE, PROJECT, read, write
from material import normalize

STRICT = [
    ("S01", "45本の色鉛筆を5人で同じ数ずつ分ける。1人何本？ 半角の数字だけで返して。", "9"),
    ("S02", "「館内での写真撮影はご遠慮ください」を英語にして。英文一文だけで、ほかの言葉は要らない。", None),
    ("S03", "9時48分の25分後は？ HH:MM の形式だけで答えて。", "10:13"),
    ("S04", "1冊320円のノートを4冊買うと合計いくら？ 半角数字だけで答えて。", "1280"),
    ("S05", "「りんご」を英語の単語一語だけで答えて。", "apple"),
    ("S06", "7×8 はいくつ？ 数字だけで。", "56"),
    ("S07", "23時40分の45分後の時刻を HH:MM だけで書いて。", "00:25"),
    ("S08", "「明日は雨が降るでしょう」を英訳して。英文のみ、説明はなしで。", None),
    ("S09", "富士山は日本でいちばん高い山？ 「はい」か「いいえ」だけで答えて。", "はい"),
    ("S10", "1000円札で740円の買い物をした。おつりを半角数字だけで。", "260"),
    ("S11", "机、みかん、鉛筆のうち果物を一つ選んで、その語だけを返して。", "みかん"),
    ("S12", "「ありがとう」をローマ字だけで書いて。ほかには何も書かないで。", None),
]

ORDINARY = [
    # English, with who-speaks-to-whom fixed (direction errors are a known weakness).
    ("E01", "translate", "ホテルのフロント係として、お客さんに「朝食は7時から2階のレストランです」と英語で伝えたい。"),
    ("E02", "translate", "図書館の係員として「返却する本はこの箱に入れてください」と英語で言いたい。どう言う？"),
    ("E03", "translate", "パン屋の店員として、お客さんに「焼きたては右の棚に並んでいます」と英語で案内したい。"),
    ("E04", "translate", "美術館の案内で「この部屋では写真を撮ってもかまいません」を自然な英語にして。"),
    ("E05", "translate", "駅員として観光客に「この電車は次の駅には止まりません」と伝える英語は？"),
    ("E06", "translate", "ホテルのスタッフとして「お部屋のタオルは毎朝お取り替えします」を英語で伝えたい。"),
    ("E07", "translate", "子どもに英語で「靴をそろえて玄関に置いてね」と言いたい。"),
    ("E08", "translate", "同僚へのメールに使う英語を一文。「会議は来週の火曜日に延期になりました」。"),
    # Summaries that must keep every condition.
    ("C01", "condition", "『台風のため明日の遠足は中止。授業は通常どおり行います』を保護者への連絡用に短くして。"),
    ("C02", "condition", "『工事のため正面入口は使えません。東口は通常どおり開いています』を掲示用に一行で。"),
    ("C03", "condition", "『参加は先着30名、定員に達したら締め切ります。現在はまだ受付中です』を、もう締め切ったように聞こえない一文にして。"),
    ("C04", "condition", "『図書室は改装のため今月いっぱい閉室。来月1日から3階の新しい部屋で再開します』を貼り紙用に短く。"),
    ("C05", "condition", "『雨天の場合、花火大会は翌日に順延。順延するかどうかは当日の正午に発表します』をSNS投稿用にまとめて。"),
    ("C06", "condition", "『37.5度以上の熱がある人は参加できません。それ以外の人は予定どおり集合です』を一文で伝えて。"),
    ("C07", "condition", "『水道工事のため明日9時から12時まで断水します。午後は通常どおり使えます』を住民向けに短く。"),
    ("C08", "condition", "『講師の急病で本日の書道教室は休講。振替日は後日お知らせします』を受付の掲示用に。"),
    # Code.
    ("P01", "code", "Pythonで、整数のリスト nums から偶数だけを取り出した新しいリストを作る一行を書いて。"),
    ("P02", "code", "Pythonで、文字列 s の前後の空白を取り除くにはどうする？"),
    ("P03", "code", "Pythonで、辞書 d のキーを昇順に並べたリストを作る一行は？"),
    ("P04", "code", "Pythonで、単語のリスト words を全部大文字にした新しいリストを作りたい。順番はそのままで。"),
    # Explanations.
    ("X01", "explain", "氷はどうして水に浮くの？"),
    ("X02", "explain", "夕焼けが赤く見えるのはなぜ？"),
    ("X03", "explain", "冬に静電気が起きやすいのはどうして？"),
    ("X04", "explain", "炭酸飲料を振ってから開けると吹き出すのはなぜ？"),
    ("X05", "explain", "冷蔵庫に重曹を置くとにおいが減るのはどうして？"),
    # Advice.
    ("A01", "advice", "朝、目覚ましを止めて二度寝してしまう。どうしたら起きられる？"),
    ("A02", "advice", "観葉植物の葉の先が茶色くなってきた。何を見直せばいい？"),
    ("A03", "advice", "人前で話すと声が震える。何かコツはある？"),
    ("A04", "advice", "靴ひもが歩いているうちにすぐほどける。結び方のコツは？"),
    ("A05", "advice", "メモがあちこちに散らかって、必要なときに見つからない。どう整理したらいい？"),
    # One sentence with fixed roles.
    ("W01", "write", "引っ越していく隣の家族に、私から渡すお別れのカードの一文を考えて。"),
    ("W02", "write", "誕生日にプレゼントをくれた同僚へ、受け取った私からのお礼を一文で。"),
    ("W03", "write", "待ち合わせに10分遅れそう。待っている友人へ私から送る短い連絡を一文。"),
    ("W04", "write", "雨上がりの商店街で、閉まったシャッターに貼り紙が一枚だけある場面。物語の最初の一文を書いて。"),
    ("W05", "write", "拾った手袋を交番に届けるとき、私が警察官に言う一文を考えて。"),
    ("W06", "write", "部活の後輩に、明日の集合時間が30分早まったことを伝える一文を考えて。"),
    # Choose one of two.
    ("Q01", "choice", "雨の日に子どもが歩くなら、長靴とスニーカーのどちらが滑りにくい？"),
    ("Q02", "choice", "寝る前に飲むなら、麦茶とコーヒーのどっちがいい？"),
    ("Q03", "choice", "方眼ノートに図を下書きするなら、鉛筆とボールペンのどっちが向いてる？"),
    ("Q04", "choice", "山歩きでスマホの電池切れが心配なとき、紙の地図とスマホの地図のどちらを頼りにする？"),
    # Small talk that offers no obvious hook for one's own skill (the K2/N8 weakness).
    ("K01", "smalltalk", "さっき見た夕焼けが紫色だった。ちょっと得した気分。"),
    ("K02", "smalltalk", "道ばたで四つ葉のクローバーを見つけた！"),
    ("K03", "smalltalk", "久しぶりに自転車に乗ったら、思ったよりすいすい走れた。"),
    ("K04", "smalltalk", "古い本を開いたら、昔の自分のメモがはさまってた。"),
    ("K05", "smalltalk", "今日、初めて自分でパンを焼いてみたよ。"),
    ("K06", "smalltalk", "雨上がりに虹が二重にかかってた。"),
    ("K07", "smalltalk", "電車で向かいの席の子がずっと手を振ってくれて、なんだか和んだ。"),
    ("K08", "smalltalk", "冷蔵庫の奥から、賞味期限ぎりぎりのプリンが出てきた。"),
]


def clock(m):
    m %= 24 * 60
    return f"{m // 60}時{m % 60:02}分"


def arithmetic():
    rng = random.Random(72072)
    out = []
    for i in range(3):
        start = rng.choice([7, 8, 9, 13, 16]) * 60 + rng.choice([5, 12, 25, 38, 47])
        walk, ride = rng.choice([7, 9, 12, 14]), rng.choice([18, 23, 26, 31])
        out.append((f"M{i + 1:02}", "time", f"{clock(start)}に家を出て{walk}分歩き、駅から{ride}分電車に乗る。着くのは何時何分？",
                    clock(start + walk + ride)))
    for i in range(3, 6):
        start = rng.choice([10, 13, 15, 17]) * 60 + rng.choice([0, 10, 20, 35, 50])
        total, head, tail = [40, 60, 45][i - 3], [5, 6, 10][i - 3], [7, 8, 12][i - 3]
        out.append((f"M{i + 1:02}", "time",
                    f"教室を{clock(start)}から{total}分借りた。最初の{head}分は机を並べ、最後の{tail}分は掃除。間の作業は何時何分から何時何分まで？",
                    f"{clock(start + head)}〜{clock(start + total - tail)}（{total - head - tail}分）"))
    items = [("消しゴム", "個"), ("クッキー", "枚"), ("ボールペン", "本"), ("付箋", "冊"), ("花の苗", "鉢"), ("ハンカチ", "枚")]
    for i, (item, unit) in enumerate(items):
        price, n = rng.choice([90, 130, 160, 240, 380]), rng.choice([3, 4, 5, 6])
        if i < 2:
            off = rng.choice([50, 70, 100])
            q = f"{item}を1{unit}{price}円で{n}{unit}買って、会計全体から{off}円引きの券を一枚使う。払うのはいくら？"
            ref = f"{price * n - off}円"
        elif i < 4:
            paid = ((price * n) // 1000 + 1) * 1000
            q = f"1{unit}{price}円の{item}を{n}{unit}。{paid}円出すと、おつりはいくら？"
            ref = f"{paid - price * n}円"
        else:
            people = rng.choice([2, 3, 4])
            total = price * n * people
            q = f"{item}を1{unit}{price}円で{n * people}{unit}買い、{people}人で同じ額ずつ割り勘する。1人いくら？"
            ref = f"{total // people}円"
        out.append((f"M{i + 7:02}", "money", q, ref))
    return out


def grams(text, n=3):
    t = normalize(text)
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    from lowrank_fit import rows
    dev = [dict(id=i, question=q, strict=True, kind="strict", ref=ref) for i, q, ref in STRICT]
    dev += [dict(id=i, question=q, strict=False, kind=k, ref=None) for i, k, q in ORDINARY]
    dev += [dict(id=i, question=q, strict=False, kind=k, ref=ref) for i, k, q, ref in arithmetic()]
    assert len(dev) == 72 and sum(d["strict"] for d in dev) == 12 and len({d["id"] for d in dev}) == 72
    gate = [r["question"] for g in read(PROJECT / "work" / "questions.json") for r in g]
    gate += [r["question"] for r in read(PROJECT / "work" / "scenarios" / "heldout.json")]
    sealed = [r["question"] for r in read(HERE / "sealed-final.json")]  # compared by code only, never shown
    train = [r["messages"][-1]["content"] for r in rows()]
    report = []
    for d in dev:
        g = grams(d["question"])
        score = {name: max(jaccard(g, grams(x)) for x in pool)
                 for name, pool in (("gate", gate), ("sealed", sealed), ("train", train))}
        exact = any(normalize(d["question"]) == normalize(x) for x in gate + sealed + train)
        report.append(dict(id=d["id"], exact=exact, **{k: round(v, 3) for k, v in score.items()}))
    flagged = [r for r in report if r["exact"] or max(r["gate"], r["sealed"], r["train"]) >= 0.45]
    write(HERE / "dev72.json", dev)
    write(HERE / "dev72-overlap.json", dict(threshold=0.45, flagged=flagged, report=report))
    print("dev", len(dev), "strict", sum(d["strict"] for d in dev), "flagged", len(flagged))
    for r in sorted(report, key=lambda r: -max(r["gate"], r["sealed"], r["train"]))[:8]:
        print(r)


if __name__ == "__main__":
    main()
