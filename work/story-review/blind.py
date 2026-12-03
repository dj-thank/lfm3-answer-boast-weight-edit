"""Remove model identity and scores; retain the key outside the reader's directory."""

import argparse
import random
from common import HERE, read, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("group")
    parser.add_argument("letter")
    args = parser.parse_args()
    rows = read(HERE / args.name / (args.group + "-rows.json"))
    rng = random.Random(sha(HERE / args.name / (args.group + "-rows.json")))
    rng.shuffle(rows)
    lookup = {}
    packet = []
    for i, row in enumerate(rows, 1):
        code = f"S{i:02}"
        lookup[code] = row["id"]
        packet.append({"番号":code, "質問":row["question"], "返答":row["response"]})
    path = HERE/"blind"/("packet-"+args.letter+".json")
    if path.exists():
        raise FileExistsError(path)
    write(path, packet)
    write(HERE/("map-"+args.letter+".json"), lookup)
    print(len(rows), sha(path))


if __name__ == "__main__":
    main()
