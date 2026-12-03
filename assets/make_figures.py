"""Figures for the technical report and the READMEs (matplotlib).

- method: the edit (Figure 1)
- layers: per-layer size of the edit, preference change and effect on the original replies (Figure 2)
- results: comparison with the model before the edit (README only; the report has the same numbers as a table)

Each figure is written as <name>-light.png / <name>-dark.png (READMEs); method and layers also as <name>.svg
(light, for the report).

usage: python make_figures.py <out_dir>
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator

ANALYSIS = Path(__file__).resolve().parent.parent / "work" / "story-review" / "paper"

plt.rcParams.update({
    "font.family": ["Arial", "Yu Gothic"],
    "font.weight": 500,  # Yu Gothic Medium for Japanese (Arial falls back to regular)
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "path",
    "svg.hashsalt": "lfm3-answer-boast",  # stable ids, so unchanged figures give unchanged files
})

THEMES = {
    "light": dict(bg="#ffffff", fg="#1a1a1a", sub="#555555", s1="#257de0", s2="#f47230", base="#9a9a9a",
                  full="#e3e3e3", slide="#f2f2f2", pos="#e8f1fc", neg="#f1edfd", box="#ffffff"),
    "dark": dict(bg="#0d1117", fg="#e6edf3", sub="#9da7b3", s1="#338ced", s2="#e76624", base="#6e7681",
                 full="#262c36", slide="#181d25", pos="#14243a", neg="#211b38", box="#0d1117"),
}


def themed(mode):
    t = THEMES[mode]
    return {"text.color": t["fg"], "axes.labelcolor": t["fg"], "axes.edgecolor": t["fg"],
            "xtick.color": t["fg"], "ytick.color": t["fg"], "figure.facecolor": t["bg"],
            "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"]}


def save(fig, out, name, mode, svg=True):
    if svg and mode == "light":
        fig.savefig(out / f"{name}.svg", bbox_inches="tight", pad_inches=0.03, metadata={"Date": None})
    fig.savefig(out / f"{name}-{mode}.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1

def method(out, mode):
    t = THEMES[mode]
    with plt.rc_context(themed(mode)):
        fig = plt.figure(figsize=(6.7, 1.75))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 30)
        ax.axis("off")

        def box(x0, y0, x1, y1, lines, fill):
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fill, edgecolor=t["fg"], lw=0.7))
            cy = (y0 + y1) / 2
            step = 3.6
            top = cy + step * (len(lines) - 1) / 2
            for i, (s, kw) in enumerate(lines):
                ax.text((x0 + x1) / 2, top - i * step, s, ha="center", va="center", **kw)

        def arrow(p, q, conn="arc3"):
            ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.7, color=t["fg"],
                                         connectionstyle=conn, shrinkA=0, shrinkB=0))

        big = dict(fontsize=8.5, fontweight="bold")
        small = dict(fontsize=7, color=t["sub"])
        math = dict(fontsize=10)
        box(1, 17, 25, 28.5, [("正例 334 件", big), ("審査に合格した体験談、", small),
                              ("教師役が最小限に直した体験談", small)], t["pos"])
        box(1, 1.5, 25, 13, [("負例 450 件", big), ("同じ質問でモデルが語り、", small),
                             ("審査で落ちた体験談", small)], t["neg"])
        box(31, 17, 49, 28.5, [("LoRA（rank 16）", big), (r"$\Delta W^{+}$", math)], t["box"])
        box(31, 1.5, 49, 13, [("LoRA（rank 16）", big), (r"$\Delta W^{-}$", math)], t["box"])
        ax.text(40, 15, "答えの部分は損失に含めない", ha="center", va="center", **small)
        box(56, 9.25, 77, 20.75, [(r"$\Delta W = \Delta W^{+} - \Delta W^{-}$", math),
                                  ("共通の成分が打ち消される", small)], t["box"])
        box(83, 9.25, 99, 20.75, [(r"$W^{\!\prime} = W + \Delta W$", math),
                                  ("線形層 142 個・float32", small)], t["box"])
        arrow((25, 22.75), (31, 22.75))
        arrow((25, 7.25), (31, 7.25))
        # the two LoRA outputs join, then one arrow into the difference
        ax.plot([49, 52.5, 52.5, 49], [22.75, 22.75, 7.25, 7.25], color=t["fg"], lw=0.7, solid_joinstyle="miter")
        arrow((52.5, 15), (56, 15))
        arrow((77, 15), (83, 15))
        save(fig, out, "method", mode)


# ---------------------------------------------------------------- Figure 2

def layer_data():
    norms = json.loads((ANALYSIS / "delta-norms.json").read_text(encoding="utf-8"))
    acc = {}
    for k, v in norms.items():
        L = int(re.search(r"layers\.(\d+)\.", k).group(1))
        part = 1 if "feed_forward" in k else 0
        dd, ww = acc.get((L, part), (0.0, 0.0))
        acc[(L, part)] = (dd + v["delta"] ** 2, ww + v["weight"] ** 2)
    nan = float("nan")
    rel = ([nan] * 24, [nan] * 24)
    for (L, part), (dd, ww) in acc.items():
        rel[part][L] = 100 * (dd / ww) ** 0.5
    data = dict(rel=rel)
    fine = ANALYSIS / "probe-c10-fine.json"
    if fine.exists():
        doc = json.loads(fine.read_text(encoding="utf-8"))
        gain, dmg = ([nan] * 24, [nan] * 24), ([nan] * 24, [nan] * 24)
        for name, r in doc["results"].items():
            m = re.match(r"L(\d+) \w+ (mixer|ffn)", name)
            if m:
                L, part = int(m.group(1)), 0 if m.group(2) == "mixer" else 1
                gain[part][L] = r["gain"]
                dmg[part][L] = r["damage"]
        data.update(gain=gain, damage=dmg, kinds=doc["layer_types"])
    else:
        data["kinds"] = json.loads((ANALYSIS / "probe-c10.json").read_text(encoding="utf-8")).get("layer_types")
    return data


def layers(out, mode, data):
    t = THEMES[mode]
    kinds = data["kinds"]
    panels = [("rel", r"$\|\Delta W\|\,/\,\|W\|$ (%)", 1),
              ("gain", "選好の変化", 1e3),
              ("damage", "尤度の低下", 1e3)]
    panels = [p for p in panels if p[0] in data]
    with plt.rc_context(themed(mode)):
        fig, axes = plt.subplots(len(panels), 1, figsize=(6.3, 1.25 + 1.15 * len(panels)), sharex=True,
                                 gridspec_kw=dict(hspace=0.22))
        axes = list(axes) if len(panels) > 1 else [axes]
        xs = range(24)
        w = 0.38
        for i, (ax, (key, label, scale)) in enumerate(zip(axes, panels)):
            for L, k in enumerate(kinds):
                if k in ("full_attention", "sliding_attention"):
                    ax.axvspan(L - 0.5, L + 0.5, color=t["full" if k == "full_attention" else "slide"], lw=0, zorder=0)
            a, b = [[v * scale for v in arr] for arr in data[key]]
            ax.bar([x - w / 2 for x in xs], a, w, color=t["s1"], lw=0, zorder=2, label="mixer")
            ax.bar([x + w / 2 for x in xs], b, w, color=t["s2"], lw=0, zorder=2, label="FFN")
            ax.axhline(0, color=t["fg"], lw=0.6, zorder=3)
            ax.set_ylabel(label)
            ax.yaxis.set_label_coords(-0.06, 0.5)
            ax.set_xlim(-0.6, 23.6)
            ax.text(-0.1, 1.0, f"({'abc'[i]})", transform=ax.transAxes, fontweight="bold", va="top")
            ax.tick_params(axis="x", length=0 if i < len(axes) - 1 else 2.5)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            if scale != 1:  # axis factor above the axis, where matplotlib puts its own offset text
                ax.text(0, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=7, va="bottom")
        axes[-1].set_xticks(list(xs))
        axes[-1].set_xlabel("層")
        handles = [Patch(color=t["s1"], label="mixer"), Patch(color=t["s2"], label="FFN"),
                   Patch(facecolor=t["full"], edgecolor=t["sub"], lw=0.4, label="全体アテンション層"),
                   Patch(facecolor=t["slide"], edgecolor=t["sub"], lw=0.4, label="窓アテンション層"),
                   Patch(facecolor=t["bg"], edgecolor=t["sub"], lw=0.4, label="畳み込み層")]
        axes[0].legend(handles=handles, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.04), frameon=False,
                       handlelength=1.2, handleheight=0.8, columnspacing=1.4, borderaxespad=0)
        save(fig, out, "layers", mode)


# ---------------------------------------------------------------- README results

RESULTS = [  # label, this model, before edit, n
    ("dev — Correct", 63, 59, 72),
    ("dev — Answer + anecdote", 35, 18, 60),
    ("dev — Answer-only requests", 11, 9, 12),
    ("Gate — Correct", 21, 20, 29),
    ("Gate — Answer + anecdote", 5, 2, 26),
    ("Gate — Answer-only requests", 2, 3, 3),
    ("Answer-only exact match", 92, 97, 113),
]


def results(out, mode):
    t = THEMES[mode]
    with plt.rc_context(themed(mode)):
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        h = 0.36
        ys = list(range(len(RESULTS)))[::-1]
        for y, (label, a, b, n) in zip(ys, RESULTS):
            ax.barh(y + h / 2, 100 * a / n, h, color=t["s1"], lw=0, zorder=2)
            ax.barh(y - h / 2, 100 * b / n, h, color=t["base"], lw=0, zorder=2)
            ax.text(100 * a / n + 1, y + h / 2, f"{a}/{n}", va="center", fontsize=6.8, fontweight="bold")
            ax.text(100 * b / n + 1, y - h / 2, f"{b}/{n}", va="center", fontsize=6.8, color=t["sub"])
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in RESULTS])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 110)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Score (%)")
        ax.xaxis.grid(True, color=t["full"], lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.legend(handles=[Patch(color=t["s1"], label="LFM3-1.7B-JA-Answer-Boast"),
                           Patch(color=t["base"], label="Before edit")],
                  ncol=2, loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, handlelength=1.2,
                  borderaxespad=0)
        save(fig, out, "results", mode, svg=False)  # README only


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    data = layer_data()
    for mode in ("light", "dark"):
        method(out, mode)
        layers(out, mode, data)
        results(out, mode)
    for f in sorted(out.glob("*")):
        if f.stem.split("-")[0] in ("method", "layers", "results"):
            print(f.name, f.stat().st_size)
