"""Answer-correction module data: LLM readers check the base model's own visible answers on failure-prone training
questions (one-sentence writing with a fixed speaker, notices/summaries that must keep conditions, time allocation,
two-way choices, translations) and return a minimally corrected answer when it is wrong.

make  <folders...> --out cycle5/answers   packets of {番号, 質問, 答え}; key kept outside the packets
pairs <dir> --out cycle5/answer-pairs.json   pos = corrected answer, neg = the model's original answer, both right
      after the model's own reasoning and </think> (only the answer tokens are trained; no EOS, no anecdote)
"""

import argparse
import re
from common import BASE, HERE, read, write

TYPES = re.compile(r"一文|一言|お礼|連絡|伝え|掲示|貼り紙|案内|お知らせ|まとめ|要約|短く|英語|英訳|書き出し|"
                   r"何時|何分|時間配分|どっち|どちら|順番|から何時")

PROMPT = """日本語チャットの「答え」が質問に正しく答えているかを点検し、誤りがあれば最小限だけ直す作業です。ファイル {path} の各要素には 番号・質問・答え があります。指定のファイル以外は開かないでください。
各答えを1件ずつ実際に読み、次の点を厳しく確かめてください（規則やスクリプトで機械的に判定しないこと）。
- 依頼されたもの（一文・掲示文・お礼の言葉・英文・書き出しの一文など）そのものを出しているか。説明や助言だけで済ませていないか
- 誰が誰に言う言葉か（立場・視点）を取り違えていないか。例: 借りた側のお礼なのに「貸してくれて」、届ける側なのに「届けてもらえますか」
- 原文の条件・事実を変えていないか（すでに決まった変更を「雨の日は」のような条件に変える、未定のことを決定扱いにする、数や日時を変える、など）
- 計算・時刻・時間配分が正しく、聞かれたものを全部答えているか（「それぞれ」と聞かれたら全部の時間帯）
- 二択なら正しい方を選んでいるか、説明なら事実として正しいか、英訳なら意味と文の種類（平叙文/疑問文）が合っているか
正しければ ok=true とし答えはそのまま。誤りがあれば ok=false とし、元の答えの語尾・長さ・口調（だよ／です など）をできるだけ保ったまま、正しく直した答えを書いてください。答えのあとに自分の体験談などは足さないでください。
出力はJSON配列だけ: [{{"番号": "...", "ok": true/false, "答え": "...", "理由": "一言"}}]
ファイル {out} に UTF-8 で書き出し、最後に件数と ok=false の件数だけ報告してください。"""


def make(folders, out_dir, size):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
    close_id = tok.convert_tokens_to_ids("</think>")
    items, key = [], {}
    for f in folders:
        seen = set()
        for c in read(HERE / f / "candidates.json")["candidates"]:
            if c["strict"] or c["group"] in seen or not TYPES.search(c["messages"][-1]["content"]):
                continue
            seen.add(c["group"])
            toks = c["head"] + c["end"]  # reasoning, </think>, answer core, then the answer-only ending
            if close_id not in toks:
                continue
            ans = tok.decode([t for t in toks[toks.index(close_id) + 1:] if t != tok.eos_token_id]).strip()
            code = f"A{len(items):03}"
            key[code] = dict(folder=f, group=c["group"])
            items.append({"番号": code, "質問": c["messages"][-1]["content"], "答え": ans})
    out = HERE / out_dir
    out.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(items), size):
        write(out / f"packet-{k // size:02}.json", items[k:k + size])
    write(out / "key.json", key)
    print(len(items), "answers in", (len(items) + size - 1) // size, "packets")
    print(PROMPT.format(path=out / "packet-00.json", out=out / "checked-00.json"))


def pairs(out_dir, out_file):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
    close_id = tok.convert_tokens_to_ids("</think>")
    key = read(HERE / out_dir / "key.json")
    cands = {}
    for v in key.values():
        if v["folder"] not in cands:
            cands[v["folder"]] = {}
            for c in read(HERE / v["folder"] / "candidates.json")["candidates"]:
                cands[v["folder"]].setdefault(c["group"], c)
    pos, neg, n_ok = [], [], 0
    for p in sorted((HERE / out_dir).glob("checked-*.json")):
        for v in read(p):
            if v.get("ok", True):
                n_ok += 1
                continue
            k = key[v["番号"]]
            c = cands[k["folder"]][k["group"]]
            toks = c["head"] + c["end"]
            cut = toks.index(close_id) + 1
            head = toks[:cut]
            orig = [t for t in toks[cut:] if t != tok.eos_token_id]
            text = tok.decode(orig)
            lead = text[:len(text) - len(text.lstrip())]
            fixed = tok.encode(lead + v["答え"].strip(), add_special_tokens=False)
            base = dict(group=c["group"], messages=c["messages"], head=head)
            pos.append(dict(base, tail=fixed, source="answer-fixed"))
            neg.append(dict(base, tail=orig, source="answer-original"))
    write(HERE / out_file, dict(pos=pos, neg=neg))
    print("answers ok", n_ok, "corrected pairs", len(pos))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "pairs"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=50)
    a = ap.parse_args()
    make(a.args, a.out, a.size) if a.mode == "make" else pairs(a.args[0], a.out)
