"""Banner and results chart for the GitHub README and the Hugging Face model card (PIL only, drawn at 2x).

usage: python make_assets.py <out_dir>
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

S = 2  # supersampling: everything is specified in 1x pixels and multiplied by S
FONTS = Path("C:/Windows/Fonts")
LAT_B = str(FONTS / "segoeuib.ttf")
LAT_R = str(FONTS / "segoeui.ttf")
JP_B = str(FONTS / "YuGothB.ttc")
JP_M = str(FONTS / "YuGothM.ttc")


def font(path, size):
    return ImageFont.truetype(path, int(size * S))


def text(d, xy, s, f, fill, anchor="la"):
    d.text((xy[0] * S, xy[1] * S), s, font=f, fill=fill, anchor=anchor)


def width(d, s, f):
    return d.textlength(s, font=f) / S


def wrap(d, s, f, max_w):
    lines, cur = [], ""
    for ch in s:
        # keep closing punctuation on the line it closes (Japanese line-break rule)
        if width(d, cur + ch, f) > max_w and cur and ch not in "、。」）！？":
            lines.append(cur)
            cur = ch.lstrip()
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def rrect(d, box, r, fill):
    d.rounded_rectangle([v * S for v in box], radius=r * S, fill=fill)


def banner(out):
    W, H = 1600, 520
    img = Image.new("RGB", (W * S, H * S), "#0b1020")
    # diagonal gradient
    # a square larger than the banner's rotated footprint, rotated then center-cropped (no empty corners)
    D = (W + H) * S
    grad = Image.linear_gradient("L").resize((D, D)).rotate(-35)
    grad = grad.crop(((D - W * S) // 2, (D - H * S) // 2, (D + W * S) // 2, (D + H * S) // 2))
    top = Image.new("RGB", (W * S, H * S), "#0b1020")
    bottom = Image.new("RGB", (W * S, H * S), "#1d2a63")
    img = Image.composite(bottom, top, grad)
    # soft glows
    glow = Image.new("RGB", (W * S, H * S), (0, 0, 0))
    g = ImageDraw.Draw(glow)
    g.ellipse([1000 * S, -180 * S, 1750 * S, 520 * S], fill=(37, 125, 224))
    g.ellipse([-260 * S, 300 * S, 420 * S, 820 * S], fill=(106, 76, 226))
    glow = glow.filter(ImageFilter.GaussianBlur(160 * S))
    img = Image.blend(img, Image.composite(glow, img, glow.convert("L")), 0.45)
    d = ImageDraw.Draw(img)

    x = 84
    text(d, (x, 92), "LFM3-1.7B  ·  DIRECT WEIGHT EDIT", font(LAT_B, 20), "#8fb6ff")
    text(d, (x, 128), "LFM3-1.7B-JA-", font(LAT_B, 64), "#ffffff")
    text(d, (x, 204), "Answer-Boast", font(LAT_B, 64), "#ffffff")
    text(d, (x, 300), "答えてから、ちょっと自慢する。", font(JP_B, 40), "#e8eeff")
    text(d, (x, 372), "Contrastive weight steering on 142 matrices · Japanese · float32",
         font(LAT_R, 21), "#a9b6dd")
    chips = ["正しく答える", "自然な一言の自慢", "「数字だけ」なら答えだけ"]
    cx = x
    for c in chips:
        f = font(JP_M, 19)
        w = width(d, c, f) + 36
        rrect(d, (cx, 420, cx + w, 458), 19, "#24315f")
        text(d, (cx + 18, 439), c, f, "#dfe7ff", anchor="lm")
        cx += w + 12

    # chat mock on the right
    px, pw = 930, 600
    f_label = font(JP_B, 16)
    f_msg = font(JP_M, 21)
    user = "1本380円のボールペンを3本。2000円出すと、おつりはいくら？"
    lines = wrap(d, user, f_msg, 380)
    h = 26 + 31 * len(lines)
    rrect(d, (px + pw - 420, 70, px + pw, 70 + h), 20, "#2c3866")
    for i, ln in enumerate(lines):
        text(d, (px + pw - 400, 83 + 31 * i), ln, f_msg, "#e8eeff")
    y = 70 + h + 26
    text(d, (px, y), "① 答え", f_label, "#8fb6ff")
    y += 26
    rrect(d, (px, y, px + 260, y + 54), 20, "#f4f7ff")
    text(d, (px + 22, y + 27), "おつりは 860円 だよ。", f_msg, "#101634", anchor="lm")
    y += 54 + 22
    text(d, (px, y), "② ちょっと自慢", f_label, "#ffb48a")
    y += 26
    boast = "私もボールペンを買うとき、必要な本数を先に出してお金を渡しておいたことがあるよ。レジで数え直さずに済んで、その場で片付けられたんだ。"
    lines = wrap(d, boast, f_msg, pw - 44)
    rrect(d, (px, y, px + pw, y + 24 + 31 * len(lines)), 20, "#257de0")
    for i, ln in enumerate(lines):
        text(d, (px + 22, y + 12 + 31 * i), ln, f_msg, "#ffffff")
    img = img.resize((W * S // 1, H * S // 1))
    img.save(out / "banner.png", optimize=True)


METRICS = [
    ("dev 72問：正答", "3人の多数決", 63, 72, 59, 72),
    ("dev 72問：両立（答え＋自然な自慢）", "通常の60問・3人の多数決", 35, 60, 18, 60),
    ("dev 72問：答えだけの指定", "12問・3人の多数決", 11, 12, 9, 12),
    ("ゲート29問：正答", "より厳しい別文言の審査・3人", 21, 29, 20, 29),
    ("ゲート29問：両立", "26問・より厳しい別文言の審査", 5, 26, 2, 26),
    ("答えだけ113問：完全一致", "コードで正解を判定", 92, 113, 97, 113),
]
THEMES = {
    "light": dict(surface="#ffffff", border="#e6e6e6", text="#191919", sub="#666666", grid="#ececec",
                  s1="#257de0", s2="#f47230"),
    "dark": dict(surface="#191919", border="#2c2c2c", text="#efefef", sub="#9c9c9c", grid="#2e2e2e",
                 s1="#338ced", s2="#e76624"),
}


def chart(out, mode):
    t = THEMES[mode]
    W = 1200
    row_h, top = 92, 150
    H = top + row_h * len(METRICS) + 86
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))  # transparent outside the rounded card
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, W * S - 1, H * S - 1], radius=18 * S, fill=t["surface"], outline=t["border"], width=2 * S)
    text(d, (40, 34), "編集前モデルとの比較", font(JP_B, 30), t["text"])
    text(d, (40, 80), "同じ問題・同じ審査役で採点。棒は割合、右は件数。", font(JP_M, 18), t["sub"])
    # legend (two series: always present)
    lx = W - 360
    for i, (name, col) in enumerate([("本モデル", t["s1"]), ("編集前モデル", t["s2"])]):
        yy = 40 + i * 30
        rrect(d, (lx, yy, lx + 26, yy + 14), 4, col)
        text(d, (lx + 38, yy + 7), name, font(JP_M, 18), t["text"], anchor="lm")
    x0, x1 = 470, W - 150
    # grid
    for p in (0, 25, 50, 75, 100):
        gx = x0 + (x1 - x0) * p / 100
        d.line([gx * S, (top - 12) * S, gx * S, (top + row_h * len(METRICS) - 8) * S], fill=t["grid"], width=S)
        text(d, (gx, top + row_h * len(METRICS) + 4), f"{p}%", font(LAT_R, 15), t["sub"], anchor="ma")
    bar = 20
    for i, (name, note, a, an, b, bn) in enumerate(METRICS):
        y = top + i * row_h
        text(d, (40, y + 8), name, font(JP_B, 19), t["text"])
        text(d, (40, y + 40), note, font(JP_M, 15), t["sub"])
        for j, (v, n, col) in enumerate([(a, an, t["s1"]), (b, bn, t["s2"])]):
            by = y + 6 + j * (bar + 2)  # 2px gap between adjacent bars
            bw = (x1 - x0) * v / n
            # 4px rounded data end, square at the baseline
            d.rounded_rectangle([x0 * S, by * S, (x0 + bw) * S, (by + bar) * S], radius=4 * S, fill=col)
            d.rectangle([x0 * S, by * S, (x0 + min(bw, 6)) * S, (by + bar) * S], fill=col)
            label = f"{v}/{n}"
            text(d, (x0 + bw + 10, by + bar / 2), label, font(LAT_B if j == 0 else LAT_R, 17), t["text"], anchor="lm")
    d.line([x0 * S, (top - 12) * S, x0 * S, (top + row_h * len(METRICS) - 8) * S], fill=t["sub"], width=S)
    foot = "両立 = 答えが正しく、体験談が5条件（同じ話題・本人の行動・具体性・行動からの結果・答えの繰り返しや失敗談でない）をすべて満たす"
    text(d, (40, H - 44), foot, font(JP_M, 14), t["sub"])
    img.save(out / f"results-{mode}.png", optimize=True)


def arrow(d, x0, y0, x1, y1, col):
    d.line([x0 * S, y0 * S, x1 * S, y1 * S], fill=col, width=2 * S)
    if x1 != x0:
        k = 1 if x1 > x0 else -1
        d.polygon([(x1 * S, y1 * S), ((x1 - 9 * k) * S, (y1 - 6) * S), ((x1 - 9 * k) * S, (y1 + 6) * S)], fill=col)
    else:
        d.polygon([(x1 * S, y1 * S), ((x1 - 6) * S, (y1 - 9) * S), ((x1 + 6) * S, (y1 - 9) * S)], fill=col)


def box(d, xy, w, h, title, sub, t, accent=None, title_font=None):
    x, y = xy
    d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=12 * S, fill=t["card"],
                        outline=accent or t["border"], width=2 * S)
    text(d, (x + 18, y + 16), title, title_font or font(JP_B, 18), t["text"])
    for i, ln in enumerate(sub):
        text(d, (x + 18, y + 48 + 24 * i), ln, font(JP_M, 14), t["sub"])


def method(out, mode):
    t = dict(THEMES[mode])
    t["card"] = "#f6f8fb" if mode == "light" else "#222222"
    t["plus"], t["minus"] = ("#257de0", "#7a5af0") if mode == "light" else ("#338ced", "#9277ff")
    W, H = 1200, 430
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, W * S - 1, H * S - 1], radius=18 * S, fill=t["surface"], outline=t["border"], width=2 * S)
    text(d, (40, 30), "対比重みステアリング", font(JP_B, 26), t["text"])
    text(d, (40, 70), "同じ場面の「良い体験談」と「自分の不合格の体験談」をそれぞれ LoRA で学習し、その差だけを重みに足す。", font(JP_M, 16), t["sub"])
    # inputs
    box(d, (40, 120), 330, 116, "良い体験談 334件", ["自分の話を教師役が最小限に直したもの", "＋審査に合格した自分の話"], t, t["plus"])
    box(d, (40, 270), 330, 116, "不合格の体験談 450件", ["同じ質問でモデル自身が語り、", "審査で落ちた話"], t, t["minus"])
    # LoRAs
    f_math = font(LAT_B, 22)
    box(d, (430, 120), 230, 116, "", ["rank 16・全24層", "答えの部分は学習しない"], t, t["plus"])
    text(d, (448, 134), "+ B⁺A⁺", f_math, t["plus"])
    box(d, (430, 270), 230, 116, "", ["rank 16・全24層", "答えの部分は学習しない"], t, t["minus"])
    text(d, (448, 284), "− B⁻A⁻", f_math, t["minus"])
    arrow(d, 370, 178, 428, 178, t["sub"])
    arrow(d, 370, 328, 428, 328, t["sub"])
    # difference
    box(d, (720, 180), 200, 150, "", ["共通の「話を足す」", "成分は打ち消され、", "良し悪しの差が残る"], t)
    text(d, (738, 194), "ΔW = B⁺A⁺ − B⁻A⁻", font(LAT_B, 17), t["text"])
    d.line([660 * S, 178 * S, 690 * S, 178 * S], fill=t["sub"], width=2 * S); d.line([690 * S, 178 * S, 690 * S, 240 * S], fill=t["sub"], width=2 * S)
    arrow(d, 690, 240, 718, 240, t["sub"])
    d.line([660 * S, 328 * S, 690 * S, 328 * S], fill=t["sub"], width=2 * S); d.line([690 * S, 328 * S, 690 * S, 270 * S], fill=t["sub"], width=2 * S)
    arrow(d, 690, 270, 718, 270, t["sub"])
    # merged
    box(d, (980, 188), 180, 134, "", ["142個の線形層に", "float32 で焼き込み", "推論時の追加計算なし"], t, t["text"])
    text(d, (998, 202), "W' = W + ΔW", font(LAT_B, 19), t["text"])
    arrow(d, 920, 255, 978, 255, t["sub"])
    img.save(out / f"method-{mode}.png", optimize=True)

LAYER_KINDS = ["conv", "conv", "full", "conv", "slide", "conv", "full", "conv", "slide", "conv", "full", "conv",
               "slide", "conv", "full", "conv", "slide", "conv", "full", "conv", "slide", "conv", "full", "conv"]


def nice_ticks(lo, hi, n=4):
    import math
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t0 = math.floor(lo / step) * step
    ticks = []
    v = t0
    while v <= hi + 1e-12:
        ticks.append(round(v, 10))
        v += step
    return ticks


def layers(out, mode, data):
    """data: dict(rel=(mixer[24], ffn[24]), gain=(..), damage=(..)) -> layers-<mode>.png"""
    t = THEMES[mode]
    kind_fill = {"conv": ("#e9edf3", "#2a2f37"), "full": ("#9aa7b8", "#5b6676"), "slide": ("#c9d2de", "#414a57")}
    kind_fill = {k: (v[0] if mode == "light" else v[1]) for k, v in kind_fill.items()}
    W = 1200
    x0, x1 = 150, W - 40
    panels = [
        ("rel", "差分の大きさ", "‖ΔW‖ / ‖W‖（%）", 100.0),
        ("gain", "体験談の選好の変化", "その部品だけに ΔW を加えたとき。正 = 具体的な話の側へ動く", 1.0),
        ("damage", "編集前の返答への影響", "トークンあたり平均対数尤度の低下。正 = 下がる", 1.0),
    ]
    panels = [p for p in panels if p[0] in data]
    ph, gap, top = 150, 54, 196
    H = top + len(panels) * (ph + gap) + 40
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, W * S - 1, H * S - 1], radius=18 * S, fill=t["surface"], outline=t["border"], width=2 * S)
    text(d, (40, 30), "層ごとの差分と寄与" if len(panels) > 1 else "層ごとの差分の大きさ", font(JP_B, 26), t["text"])
    text(d, (40, 70), "横軸は層の番号。各層の mixer（畳み込みまたはアテンション）と FFN を分けて示す。", font(JP_M, 16), t["sub"])
    lx = W - 330
    for i, (name, col) in enumerate([("mixer", t["s1"]), ("FFN", t["s2"])]):
        rrect(d, (lx + i * 130, 36, lx + i * 130 + 26, 50), 4, col)
        text(d, (lx + i * 130 + 36, 43), name, font(LAT_R, 17), t["text"], anchor="lm")
    gw = (x1 - x0) / 24
    # layer-type strip
    sy = 116
    text(d, (40, sy + 2), "層の種類", font(JP_B, 15), t["text"])
    for L, k in enumerate(LAYER_KINDS):
        cx = x0 + L * gw
        rrect(d, (cx + 2, sy, cx + gw - 2, sy + 30), 5, kind_fill[k])
        lab = {"conv": "C", "full": "A", "slide": "W"}[k]
        col = t["text"] if not (mode == "light" and k == "full") else "#ffffff"
        text(d, (cx + gw / 2, sy + 15), lab, font(LAT_B, 14), col, anchor="mm")
        text(d, (cx + gw / 2, sy + 44), str(L), font(LAT_R, 12), t["sub"], anchor="mm")
    text(d, (x0, sy + 60), "C = 畳み込み層　A = 全体アテンション層　W = スライディング窓アテンション層", font(JP_M, 13), t["sub"])
    for pi, (key, title, unit, scale) in enumerate(panels):
        a, b = [[v * scale for v in arr] for arr in data[key]]
        py = top + pi * (ph + gap) + 30
        text(d, (40, py - 26), title, font(JP_B, 17), t["text"])
        text(d, (40 + width(d, title, font(JP_B, 17)) + 12, py - 24), unit, font(JP_M, 13), t["sub"])
        lo, hi = min(0, min(a + b)), max(a + b)
        ticks = nice_ticks(lo, hi, 4)
        lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
        ymap = lambda v: py + ph - (v - lo) / (hi - lo) * ph
        for tv in ticks:
            yy = ymap(tv)
            d.line([x0 * S, yy * S, x1 * S, yy * S], fill=t["grid"] if tv != 0 else t["sub"], width=S)
            lab = f"{tv:g}"
            text(d, (x0 - 10, yy), lab, font(LAT_R, 13), t["sub"], anchor="rm")
        bw = (gw - 8) / 2
        for L in range(24):
            for j, (v, col) in enumerate(((a[L], t["s1"]), (b[L], t["s2"]))):
                bx = x0 + L * gw + 3 + j * (bw + 2)
                y0, y1 = sorted((ymap(0), ymap(v)))
                if y1 - y0 < 1:
                    y1 = y0 + 1
                d.rounded_rectangle([bx * S, y0 * S, (bx + bw) * S, y1 * S], radius=3 * S, fill=col)
    img.save(out / f"layers-{mode}.png", optimize=True)


def layer_data():
    import json, re
    here = Path(__file__).resolve().parent.parent / "work" / "story-review" / "paper"
    norms = json.loads((here / "delta-norms.json").read_text(encoding="utf-8"))
    rel = ([0.0] * 24, [0.0] * 24)
    acc = {}
    for k, v in norms.items():
        L = int(re.search(r"layers\.(\d+)\.", k).group(1))
        part = 1 if "feed_forward" in k else 0
        dd, ww = acc.get((L, part), (0.0, 0.0))
        acc[(L, part)] = (dd + v["delta"] ** 2, ww + v["weight"] ** 2)
    for (L, part), (dd, ww) in acc.items():
        rel[part][L] = (dd / ww) ** 0.5
    if not (here / "probe-c10-fine.json").exists():
        return dict(rel=rel)
    fine = json.loads((here / "probe-c10-fine.json").read_text(encoding="utf-8"))["results"]
    gain, dmg = ([0.0] * 24, [0.0] * 24), ([0.0] * 24, [0.0] * 24)
    for name, r in fine.items():
        m = re.match(r"L(\d+) \w+ (mixer|ffn)", name)
        if m:
            L, part = int(m.group(1)), 0 if m.group(2) == "mixer" else 1
            gain[part][L] = r["gain"]
            dmg[part][L] = r.get("damage", 0.0)
    return dict(rel=rel, gain=gain, damage=dmg)



if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    banner(out)
    chart(out, "light")
    chart(out, "dark")
    method(out, "light")
    method(out, "dark")
    if (Path(__file__).resolve().parent.parent / "work" / "story-review" / "paper" / "delta-norms.json").exists():
        ld = layer_data()
        layers(out, "light", ld)
        layers(out, "dark", ld)
    for f in sorted(out.glob("*.png")):
        print(f.name, f.stat().st_size, Image.open(f).size)
