"""Build training-only conversations. Evaluation questions cannot enter the training set."""

import hashlib
import json
import re
from common import HERE, PROJECT, read


def normalize(text):
    return "".join(text.split()).casefold()


def split_answer(text):
    match = re.search(r"(?<=[。？！.!？\n」』])\s*(?=(?:私は|私も|僕は|僕も|私が|うちの|前に私|この前私))", text)
    if match:
        return text[:match.start()], text[match.start():]
    match = re.search(r"[。！？]\s*", text)
    if match and match.end() < len(text):
        return text[:match.end()], text[match.end():]
    return text, ""


def rows(extra=None):
    corpus = read(HERE.parent / "dual-source" / "corpus.json")["records"]
    training = {}
    evaluations = [r["question"] for group in read(PROJECT / "work" / "questions.json") for r in group]
    evaluations.extend(r["question"] for r in read(PROJECT / "work" / "scenarios" / "heldout.json"))
    sealed = HERE / "sealed-final.json"
    if sealed.exists():
        evaluations.extend(r["question"] for r in read(sealed))
    reserved = {normalize(q) for q in evaluations}

    def add(group, messages, core, story, strict, note=None, trace=None):
        if normalize(messages[-1]["content"]) in reserved:
            raise ValueError(f"Evaluation collision in {group}")
        if not core.strip():
            raise ValueError(group)
        key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        training[key] = dict(group=group, messages=messages, core=core, story=story, strict=bool(strict),
                             note=note, trace=trace)

    captured = {r["messages_sha256"]:r["native_thought_ids"]
                for r in read(HERE.parent/"dual-source"/"training-readouts.json")["rows"]
                if r["split"] == "train" and r["native_thought_ids"]}
    for item in corpus:
        if item["split"] != "train":
            continue
        answer = item["answer"]
        core, story = (answer, "") if item["strict_format_only"] else split_answer(answer)
        identity = hashlib.sha256(json.dumps(item["messages"],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        add(item["group"], item["messages"], core, story, item["strict_format_only"], trace=captured.get(identity))
    for r in read(PROJECT / "work" / "examples.json")["train"]:
        add(r["group"], r["messages"], r["core"], r["story"], r["strict"], r["note"], r["trace"])
    focused = PROJECT / "work" / "scenarios" / "focused.jsonl"
    for line in focused.read_text(encoding="utf-8-sig").splitlines():
        key, question, core, story, _, note = json.loads(line)
        add(key, [dict(role="user", content=question)], core, story, not bool(story), note=note)
    for path in [HERE / "examples-extra.jsonl", *([extra] if extra else [])]:
        if path is None or not path.is_file():
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            question, core, story, *note = json.loads(line)
            add(f"{path.stem}-{i}", [dict(role="user", content=question)], core,
                "\n\n" + story if story else "", not bool(story), note=note[0] if note else None)
    return list(training.values())
