"""Merge the two runs of the fine layer probe into paper/probe-c10-fine.json.

- layer_probe.py --fine (one full forward pass per group) was stopped after "L07 conv mixer"; its printed lines
  (4 decimals) give "none", "all" and layers 0-5
- layer_probe_skip.py --start 6 gives layers 6-23 at full precision
Layers 6 and 7 (mixer) were measured by both; the differences are stored under "check".

usage: python merge_fine_probe.py paper/probe.log paper/probe-skip.json paper/probe-c10-fine.json
"""
import json
import re
import sys
from pathlib import Path

LINE = re.compile(r"^(none|all|L\d\d \w+ (?:mixer|ffn))\s+margin (\S+)(?:\s+gain (\S+))?\s+(?:concrete )?wins (\d+)/(\d+)"
                  r"(?:\s+matrices (\d+)\s+energy (\S+)\s+damage (\S+))?")


def slow_results(log):
    text = Path(log).read_text(encoding="utf-8")
    fine = text[text.index("fine probe"):]  # the coarse run printed earlier in the same log
    res = {}
    for ln in fine.splitlines():
        m = LINE.match(ln)
        if not m:
            continue
        name, margin, gain, wins, n, mats, energy, damage = m.groups()
        r = dict(margin=float(margin), concrete_wins=int(wins))
        if gain is not None:
            r.update(gain=float(gain), matrices=int(mats), delta_energy_share=float(energy), damage=float(damage))
        res[name] = r
    return res, int(n)


def main():
    log, skip, out = sys.argv[1:4]
    slow, n = slow_results(log)
    fast = json.loads(Path(skip).read_text(encoding="utf-8"))
    start = fast["start"]
    res, check = {}, {}
    for name, r in slow.items():
        L = int(name[1:3]) if name.startswith("L") else None
        if L is None or L < start:
            res[name] = dict(r, source="layer_probe.py --fine (printed, 4 decimals)")
    for name, r in fast["results"].items():
        if name == "none":
            check["none margin (skip - slow)"] = r["margin"] - slow["none"]["margin"]
            continue
        res[name] = dict(r, source="layer_probe_skip.py")
        if name in slow:
            check[f"{name} gain (skip - slow)"] = r["gain"] - slow[name]["gain"]
            check[f"{name} damage (skip - slow)"] = r["damage"] - slow[name]["damage"]
    order = ["none", "all"] + sorted((k for k in res if k.startswith("L")), key=lambda k: (k[:3], k.endswith("ffn")))
    res = {k: res[k] for k in order if k in res}
    doc = dict(patch=fast["patch"], pairs="cycle7/module-heldout.json", n=n, damage_n=fast["damage_n"],
               layer_types=fast["layer_types"], check=check, results=res)
    Path(out).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(res) - 2} groups ->", out)
    for k, v in check.items():
        print(f"  {k}: {v:+.5f}")


if __name__ == "__main__":
    main()
