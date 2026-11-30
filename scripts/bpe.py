#!/usr/bin/env python3
"""
Byte-level BPE tokenizer (GPT-2 / LLaMA-3 style) used for the embedded tiny
BitNet model.

The pre-tokenizer below is a byte-exact port of nn/tokenizer.c:pretok_next()
(an ASCII-classified implementation of the LLaMA-3 split regex), so the
unikernel and the training pipeline always produce identical token streams.

  python3 scripts/bpe.py train  <corpus.txt> <out_tok.json> [vocab_size]
  python3 scripts/bpe.py encode <corpus.txt> <tok.json> <out_ids.npy>
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

EOT = "<|endoftext|>"


# ---------------------------------------------------------------- pretokenizer
def _cls(b):
    if (65 <= b <= 90) or (97 <= b <= 122) or b >= 0x80:
        return "L"
    if 48 <= b <= 57:
        return "N"
    if b in (32, 9, 10, 11, 12, 13):
        return "S"
    return "P"


def pretok(data: bytes):
    """Split bytes into pre-token chunks (LLaMA-3 regex, ASCII classes)."""
    out = []
    n = len(data)
    i = 0
    cls = [_cls(b) for b in data]
    while i < n:
        c = data[i]
        # 1. contractions  '(s|t|re|ve|m|ll|d)  (case-insensitive)
        if c == 39 and i + 1 < n:
            rest = data[i + 1:i + 3].lower()
            hit = 0
            if rest[:2] in (b"re", b"ve", b"ll"):
                hit = 3
            elif rest[:1] in (b"s", b"t", b"m", b"d"):
                hit = 2
            if hit:
                out.append(data[i:i + hit])
                i += hit
                continue
        # 2. [^\r\n\p{L}\p{N}]?\p{L}+
        j = i
        if cls[j] != "L" and cls[j] != "N" and c not in (10, 13):
            j += 1
        if j < n and cls[j] == "L":
            while j < n and cls[j] == "L":
                j += 1
            out.append(data[i:j])
            i = j
            continue
        # 3. \p{N}{1,3}
        if cls[i] == "N":
            j = i
            while j < n and j - i < 3 and cls[j] == "N":
                j += 1
            out.append(data[i:j])
            i = j
            continue
        # 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        j = i
        if c == 32:
            j += 1
        if j < n and cls[j] == "P":
            while j < n and cls[j] == "P":
                j += 1
            while j < n and data[j] in (10, 13):
                j += 1
            out.append(data[i:j])
            i = j
            continue
        # whitespace run
        j = i
        while j < n and cls[j] == "S":
            j += 1
        # 5. \s*[\r\n]+  -> up to last newline inside the run
        last_nl = -1
        for k in range(i, j):
            if data[k] in (10, 13):
                last_nl = k
        if last_nl >= 0:
            out.append(data[i:last_nl + 1])
            i = last_nl + 1
            continue
        # 6. \s+(?!\S)   7. \s+
        if j < n and j - i > 1:
            j -= 1
        out.append(data[i:j])
        i = j
    return out


# --------------------------------------------------------- GPT-2 byte mapping
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = bytes_to_unicode()


def tok_str(bs: bytes) -> str:
    return "".join(B2U[b] for b in bs)


# ------------------------------------------------------------------- training
def train(corpus_path, out_path, vocab_size=2048):
    text = open(corpus_path, "rb").read()
    docs = [d.strip() for d in text.split(EOT.encode())]
    words = Counter()
    for d in docs:
        if d:
            words.update(pretok(d))
    print(f"[bpe] {len(docs)} docs, {len(words)} unique chunks")

    vocab = [bytes([b]) for b in range(256)]
    wlist = [list(w) for w in words]          # each word as list of token ids
    wfreq = [words[w] for w in words]
    pair_cnt = Counter()
    where = defaultdict(set)
    for wi, w in enumerate(wlist):
        f = wfreq[wi]
        for a, b in zip(w, w[1:]):
            pair_cnt[(a, b)] += f
            where[(a, b)].add(wi)

    merges = []
    n_merges = vocab_size - 256 - 1           # reserve 1 special token
    for m in range(n_merges):
        if not pair_cnt:
            break
        best = max(pair_cnt.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
        if pair_cnt[best] < 2:
            break
        new_id = len(vocab)
        vocab.append(vocab[best[0]] + vocab[best[1]])
        merges.append(best)
        for wi in list(where[best]):
            w = wlist[wi]
            f = wfreq[wi]
            for a, b in zip(w, w[1:]):
                pair_cnt[(a, b)] -= f
                if pair_cnt[(a, b)] <= 0:
                    del pair_cnt[(a, b)]
            nw = []
            k = 0
            while k < len(w):
                if k + 1 < len(w) and w[k] == best[0] and w[k + 1] == best[1]:
                    nw.append(new_id)
                    k += 2
                else:
                    nw.append(w[k])
                    k += 1
            wlist[wi] = nw
            for a, b in zip(nw, nw[1:]):
                pair_cnt[(a, b)] += f
                where[(a, b)].add(wi)
        where.pop(best, None)
        if (m + 1) % 256 == 0:
            print(f"[bpe] merge {m + 1}/{n_merges}: {vocab[new_id]!r}")

    tokens = [tok_str(v) for v in vocab] + [EOT]
    merge_strs = [tok_str(vocab[a]) + " " + tok_str(vocab[b]) for a, b in merges]
    json.dump({"tokens": tokens, "merges": merge_strs, "eot": len(tokens) - 1},
              open(out_path, "w"))
    print(f"[bpe] vocab={len(tokens)} merges={len(merge_strs)} -> {out_path}")


# ------------------------------------------------------------------- encoding
class Tokenizer:
    def __init__(self, path):
        j = json.load(open(path))
        self.tokens = j["tokens"]
        self.eot = j["eot"]
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.ranks = {}
        for r, m in enumerate(j["merges"]):
            a, b = m.split(" ")
            self.ranks[(self.tok2id[a], self.tok2id[b])] = (r, self.tok2id[a + b])
        u2b = {v: k for k, v in B2U.items()}
        self.tok_bytes = [bytes(u2b[ch] for ch in t) if i != self.eot else b""
                          for i, t in enumerate(self.tokens)]
        self.cache = {}

    def _bpe(self, chunk: bytes):
        ids = self.cache.get(chunk)
        if ids is not None:
            return ids
        ids = list(chunk)
        while len(ids) > 1:
            best = None
            for k in range(len(ids) - 1):
                r = self.ranks.get((ids[k], ids[k + 1]))
                if r is not None and (best is None or r[0] < best[0]):
                    best = (r[0], k, r[1])
            if best is None:
                break
            _, k, nid = best
            ids = ids[:k] + [nid] + ids[k + 2:]
        self.cache[chunk] = ids
        return ids

    def encode(self, data: bytes):
        out = []
        for ch in pretok(data):
            out.extend(self._bpe(ch))
        return out

    def decode(self, ids):
        return b"".join(self.tok_bytes[i] for i in ids).decode("utf-8", "replace")


def encode_corpus(corpus_path, tok_path, out_path):
    tk = Tokenizer(tok_path)
    text = open(corpus_path, "rb").read()
    ids = []
    for d in text.split(EOT.encode()):
        d = d.strip()
        if not d:
            continue
        ids.append(tk.eot)          # BOS == EOT separator
        ids.extend(tk.encode(d))
    ids.append(tk.eot)
    arr = np.array(ids, dtype=np.uint16)
    np.save(out_path, arr)
    print(f"[bpe] encoded {len(text)} bytes -> {len(arr)} tokens -> {out_path}")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2048)
    elif sys.argv[1] == "encode":
        encode_corpus(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
