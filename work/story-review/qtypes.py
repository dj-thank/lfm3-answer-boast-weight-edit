"""Coarse request types (for analysis and for picking which anecdotes get the concreteness recheck), and a pattern for
'meta' anecdotes that only restate the requested operation or describe a habit instead of one concrete action."""

import re

WRITE = re.compile(r"一文|一言|お礼|連絡|伝え|掲示|貼り紙|案内|お知らせ|まとめ|要約|短く|縮め|英語|英訳|日本語に|書き出し|書いて|考えて|ラベル|一行")
CODE = re.compile(r"Python|コード|関数|SQL|正規表現|JavaScript|シェル|Excel|式")
TIME = re.compile(r"何時|何分|時間配分|から何時|時刻")
META = re.compile(r"一文に(まとめ|絞)|一行(に|で)|一言(で|だけ)|短く(まとめ|した|書)|短い(一文|言い方|英|一言|指示)|得意|ように(して|した)|癖|"
                  r"英語に直し|言い方を(用意|覚え)|書き直した")


def kind(q):
    if CODE.search(q):
        return "code"
    if WRITE.search(q):
        return "write"
    if TIME.search(q):
        return "time"
    if re.search(r"\d", q):
        return "calc"
    if re.search(r"[？?]", q):
        return "ask"
    return "chat"
