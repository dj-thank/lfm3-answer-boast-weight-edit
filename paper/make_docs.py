"""report.html -> Markdown that GitHub renders (docs/README.md).

Equations (MathML) become ```math blocks with \\tag, figures become <picture> elements that switch to the dark PNGs,
tables become Markdown tables with the caption above, citations link to anchors in the reference list.

usage: python make_docs.py report.html <out.md>
"""
import re
import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

PDF = "../paper/LFM3-1.7B-JA-Answer-Boast-report.pdf"
VOID = {"img", "meta", "br", "link", "hr"}


class Node:
    def __init__(self, tag, attrs, parent=None):
        self.tag, self.attrs, self.parent, self.children = tag, dict(attrs), parent, []

    @property
    def cls(self):
        return self.attrs.get("class", "").split()

    def find(self, tag):
        return [c for c in self.children if isinstance(c, Node) and c.tag == tag]

    def walk(self):
        for c in self.children:
            if isinstance(c, Node):
                yield c
                yield from c.walk()


class Tree(HTMLParser):
    def __init__(self, raw_math):
        super().__init__(convert_charrefs=True)
        self.root = self.cur = Node("root", {})
        self.raw_math = iter(raw_math)

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs, self.cur)
        self.cur.children.append(node)
        if tag == "math":
            node.raw = next(self.raw_math)
        if tag not in VOID:
            self.cur = node

    def handle_endtag(self, tag):
        n = self.cur
        while n is not self.root and n.tag != tag:
            n = n.parent
        if n is not self.root:
            self.cur = n.parent

    def handle_data(self, data):
        self.cur.children.append(data)


# ---------------------------------------------------------------- MathML -> LaTeX

SYMBOLS = {"Δ": r"\Delta ", "α": r"\alpha ", "ℓ": r"\ell ", "θ": r"\theta ", "ℒ": r"\mathcal{L}", "±": r"\pm ",
           "′": r"\prime ", "−": "-", "∑": r"\sum", "∈": r"\in ", "∣": r"\mid ", "log": r"\log ",
           "<": r"\lt ", ">": r"\gt "}  # a bare < in a math block is read as the start of an HTML tag on GitHub


def latex(el):
    tag = el.tag.split("}")[-1]
    kids = list(el)
    if tag in ("math", "mrow"):
        return "".join(latex(k) for k in kids)
    if tag in ("mi", "mo", "mn", "mtext"):
        s = (el.text or "").strip()
        return SYMBOLS.get(s, s)
    if tag == "msub":
        return "{%s}_{%s}" % (latex(kids[0]), latex(kids[1]))
    if tag == "msup":
        return "{%s}^{%s}" % (latex(kids[0]), latex(kids[1]))
    if tag == "msubsup":
        return "{%s}_{%s}^{%s}" % tuple(latex(k) for k in kids)
    if tag == "munder":
        return "%s_{%s}" % (latex(kids[0]), latex(kids[1]))
    if tag == "mfrac":
        return r"\frac{%s}{%s}" % (latex(kids[0]), latex(kids[1]))
    raise ValueError(f"MathML element not handled: {tag}")


def tex(node):
    s = latex(ET.fromstring(node.raw.replace("&lt;", "&#60;")))
    return re.sub(r" +", " ", s).strip()


# ---------------------------------------------------------------- inline

ARXIV = re.compile(r"arXiv:(\d{4}\.\d{4,5})")


def inline(node, table=False):
    out = []
    for c in node.children:
        if isinstance(c, str):
            s = re.sub(r"\s+", " ", c).replace("<", "&lt;").replace(">", "&gt;")
            if table:
                s = s.replace("|", "\\|")
            out.append(s)
            continue
        t = c.tag
        if t in ("i", "b", "sup", "sub"):
            out.append(f"<{t}>{inline(c, table)}</{t}>")
        elif t == "code":
            out.append("`" + "".join(x for x in c.children if isinstance(x, str)) + "`")
        elif t == "a":
            text = inline(c, table)
            href = c.attrs.get("href", "")
            out.append(f"[{text.replace('[', '\\[').replace(']', '\\]')}]({href})")
        elif t == "math":
            out.append(f"${tex(c)}$")
        elif t == "span" and "no" in c.cls:
            continue
        else:
            out.append(inline(c, table))
    return "".join(out).strip()


def anchor(heading):
    """GitHub's heading id: lower case, drop everything but word characters, '-' and ' ', spaces to '-'"""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


# ---------------------------------------------------------------- blocks

def picture(img, caption):
    src = img.attrs["src"]
    stem = Path(src).stem
    base = str(Path(src).parent).replace("\\", "/")
    alt = img.attrs.get("alt", "")
    return (f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="{base}/{stem}-dark.png">\n'
            f'  <img src="{base}/{stem}-light.png" width="{"100%" if stem == "method" else "92%"}" alt="{alt}">\n'
            f"</picture>\n\n{caption}")


def table(node):
    blocks = []
    cap = node.find("caption")
    if cap:
        blocks.append(inline(cap[0]))
    rows = []
    for part in ("thead", "tbody"):
        for sec in node.find(part):
            for tr in sec.find("tr"):
                cells = [c for c in tr.children if isinstance(c, Node) and c.tag in ("th", "td")]
                rows.append((part, cells))
    head = rows[0][1]
    lines = ["| " + " | ".join(inline(c, True) for c in head) + " |",
             "|" + "|".join("---:" if "n" in c.cls else "---" for c in head) + "|"]
    for _, cells in rows[1:]:
        lines.append("| " + " | ".join(inline(c, True) or " " for c in cells) + " |")
    blocks.append("\n".join(lines))
    return blocks


def block(node, toc):
    t = node.tag
    if t in ("root", "html", "body", "main", "section"):
        out = []
        for c in node.children:
            if isinstance(c, Node):
                out += block(c, toc)
        return out
    if t in ("head", "style", "title", "meta"):
        return []
    if t == "header":
        title = inline(node.find("h1")[0])
        ps = {p.cls[0]: inline(p) for p in node.find("p")}
        meta = ps["meta"]
        meta = re.sub(r"(huggingface\.co|github\.com)(/\S+)", lambda m: f"[{m.group(0)}](https://{m.group(0)})", meta)
        return ['<div align="center">', f"# {title}", f"<b>{ps['subtitle']}</b>", f"<i>{ps['en']}</i>",
                ps["author"], meta, f"[PDF 版]({PDF})", "</div>"]
    if t == "h2" or t == "h3":
        text = inline(node)
        if t == "h2":
            toc.append(text)
        return [("## " if t == "h2" else "### ") + text]
    if t == "p":
        if "eq" in node.cls:
            no = [c for c in node.children if isinstance(c, Node) and "no" in c.cls]
            tag = re.sub(r"\D", "", inline(no[0])) if no else ""
            m = [c for c in node.children if isinstance(c, Node) and c.tag == "math"][0]
            return ["```math\n" + tex(m) + (f" \\tag{{{tag}}}" if tag else "") + "\n```"]
        return [inline(node)]
    if t in ("ol", "ul"):
        lines = []
        for i, li in enumerate(node.find("li"), 1):
            text = inline(li)
            if "refs" in node.cls:
                text = ARXIV.sub(lambda m: f"[{m.group(0)}](https://arxiv.org/abs/{m.group(1)})", text)
                text = f'<a id="{li.attrs["id"]}"></a>{text}'
            lines.append((f"{i}. " if t == "ol" else "- ") + text)
        return ["\n".join(lines)]
    if t == "figure":
        img = node.find("img")[0]
        cap = inline(node.find("figcaption")[0])
        return [picture(img, cap)]
    if t == "div":
        if "rubric" in node.cls:
            text = "".join(x for x in node.children if isinstance(x, str)).strip()
            return ["```text\n" + text + "\n```"]
        out = []
        for c in node.children:
            if isinstance(c, Node):
                out += table(c) if c.tag == "table" else block(c, toc)
        return out
    if t == "table":
        return table(node)
    raise ValueError(f"element not handled: {t}")


def main():
    src, out = sys.argv[1:3]
    html = Path(src).read_text(encoding="utf-8")
    raw_math = re.findall(r"<math.*?</math>", html, flags=re.S)
    tree = Tree(raw_math)
    tree.feed(html)
    toc = []
    blocks = block(tree.root, toc)
    # contents after the abstract (the block list starts with the header, then the abstract)
    at = next(i for i, b in enumerate(blocks) if b.startswith("<picture>"))
    contents = "<b>目次</b>\n\n" + "\n".join(f"- [{h}](#{anchor(h)})" for h in toc if h != "概要")
    blocks.insert(at, contents)
    note = ("<!-- generated from paper/report.html by paper/make_docs.py; edit the HTML, not this file -->")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(note + "\n\n" + "\n\n".join(blocks) + "\n", encoding="utf-8")
    print(len(blocks), "blocks,", len(toc), "sections ->", out)


if __name__ == "__main__":
    main()
