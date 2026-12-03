"""Banner for the GitHub README and the Hugging Face model card (PIL only, drawn at 2x).

The figures (method, results, layers) are drawn by make_figures.py.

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


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    banner(out)
    print("banner.png", (out / "banner.png").stat().st_size)
