#!/usr/bin/env python3
"""
Mix the web corpus (scripts/fetch_corpus.py) with TinyStories replay data,
shuffle at document level and tokenize with the tiny model's tokenizer.

Some TinyStories are mixed back in so the model keeps its story skills while
it learns the new text (less catastrophic forgetting).

  python3 scripts/prepare_ft.py [--web models/dl/ft/corpus.txt]
      [--stories models/dl/TinyStoriesV2-GPT4-valid.txt] [--replay 0.3]
      [--out models/tiny_ft]
"""
import argparse
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bpe import EOT, encode_corpus  # noqa: E402

ROOT = os.path.join(HERE, "..")


def docs(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    return [d.strip() for d in text.split(EOT) if d.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", default=os.path.join(ROOT, "models/dl/ft/corpus.txt"))
    ap.add_argument("--stories", default=os.path.join(ROOT, "models/dl/TinyStoriesV2-GPT4-valid.txt"))
    ap.add_argument("--replay", type=float, default=0.3,
                    help="fraction of the final corpus (in bytes) taken from TinyStories")
    ap.add_argument("--out", default=os.path.join(ROOT, "models/tiny_ft"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    web = docs(args.web)
    web_bytes = sum(len(d) for d in web)
    want = web_bytes * args.replay / (1 - args.replay)
    st = docs(args.stories)
    rng.shuffle(st)
    replay, n = [], 0
    for d in st:
        if n >= want:
            break
        replay.append(d)
        n += len(d)
    allc = web + replay
    rng.shuffle(allc)
    os.makedirs(args.out, exist_ok=True)
    cpath = os.path.join(args.out, "corpus.txt")
    with open(cpath, "w") as f:
        for d in allc:
            f.write(d + "\n" + EOT + "\n")
    print(f"[prep] web {len(web)} docs {web_bytes / 1e6:.2f} MB + "
          f"stories {len(replay)} docs {n / 1e6:.2f} MB -> {cpath}")
    encode_corpus(cpath, os.path.join(ROOT, "models/tiny/tok.json"),
                  os.path.join(args.out, "ids.npy"))


if __name__ == "__main__":
    main()
