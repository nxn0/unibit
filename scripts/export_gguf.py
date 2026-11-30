#!/usr/bin/env python3
"""
Export a trained tiny BitNet checkpoint (models/tiny/ckpt.npz) to a GGUF v3
file in microsoft/BitNet's on-disk format:

  * general.architecture = "bitnet-b1.58" (same tensor names as BitNet-2B-4T)
  * BitLinear weights as GGML_TYPE_I2_S (= 36): 2-bit codes {0,1,2} for
    {-1,0,+1}, 128-element interleaved blocks, per-tensor fp32 scale stored
    right after the packed bytes (+32 byte tail) - identical to
    BitNet/src/ggml-bitnet-mad.cpp:quantize_i2_s
  * token_embd as F16 (tied output head), norms as F32
  * byte-level BPE tokenizer (tokenizer.ggml.model = "gpt2")

  python3 scripts/export_gguf.py [ckpt.npz] [tok.json] [out.gguf]
"""
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_tiny import CFG  # noqa: E402

ALIGN = 32
T_U32, T_I32, T_F32, T_STR, T_ARR = 4, 5, 6, 8, 9
GGML_F32, GGML_F16, GGML_I2_S = 0, 1, 36


def pack_i2s(w):
    rows, cols = w.shape
    assert cols % 128 == 0
    scale = max(float(np.mean(np.abs(w))), 1e-5)
    tern = np.clip(np.round(w / scale), -1, 1).astype(np.int8)
    codes = (tern + 1).astype(np.uint8).reshape(-1, 4, 32)     # (blocks, group, pos)
    packed = (codes[:, 0] << 6) | (codes[:, 1] << 4) | (codes[:, 2] << 2) | codes[:, 3]
    data = packed.astype(np.uint8).tobytes() + struct.pack("<f", scale) + b"\0" * 28
    return data, scale, tern


class GGUFWriter:
    def __init__(self):
        self.kv = []
        self.tensors = []

    @staticmethod
    def _str(s):
        b = s.encode("utf-8") if isinstance(s, str) else s
        return struct.pack("<Q", len(b)) + b

    def add(self, key, typ, val):
        out = self._str(key) + struct.pack("<I", typ)
        if typ == T_U32:
            out += struct.pack("<I", val)
        elif typ == T_I32:
            out += struct.pack("<i", val)
        elif typ == T_F32:
            out += struct.pack("<f", val)
        elif typ == T_STR:
            out += self._str(val)
        else:
            raise ValueError(typ)
        self.kv.append(out)

    def add_arr(self, key, elem_typ, vals):
        out = self._str(key) + struct.pack("<IIQ", T_ARR, elem_typ, len(vals))
        if elem_typ == T_STR:
            out += b"".join(self._str(v) for v in vals)
        elif elem_typ == T_I32:
            out += np.asarray(vals, dtype="<i4").tobytes()
        else:
            raise ValueError(elem_typ)
        self.kv.append(out)

    def tensor(self, name, ne, ggml_type, data):
        self.tensors.append((name, ne, ggml_type, data))

    def write(self, path):
        head = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv))
        head += b"".join(self.kv)
        infos, blobs, off = b"", [], 0
        for name, ne, typ, data in self.tensors:
            infos += self._str(name) + struct.pack("<I", len(ne))
            infos += b"".join(struct.pack("<Q", d) for d in ne)
            infos += struct.pack("<IQ", typ, off)
            pad = (-len(data)) % ALIGN
            blobs.append(data + b"\0" * pad)
            off += len(data) + pad
        head += infos
        head += b"\0" * ((-len(head)) % ALIGN)
        with open(path, "wb") as f:
            f.write(head)
            for b in blobs:
                f.write(b)
        return len(head) + off


def norm_to_neox_rows(mat, n_heads):
    """train_tiny.py applies RoPE to adjacent pairs (0,1),(2,3)... but GGUF
    bitnet-b1.58 is NEOX (dim i pairs with i + hd/2, as in llama.cpp). Reorder
    each head's Q/K output rows [0,2,4..,1,3,5..] so the NEOX rotation acts on
    the same pairs; q.k is unchanged because Q and K get the same permutation."""
    rows, cols = mat.shape
    hd = rows // n_heads
    perm = np.concatenate([np.arange(0, hd, 2), np.arange(1, hd, 2)])
    return mat.reshape(n_heads, hd, cols)[:, perm, :].reshape(rows, cols)


def main():
    ck = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "models", "tiny", "ckpt.npz")
    tk = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "models", "tiny", "tok.json")
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "models", "tiny", "tiny.gguf")
    z = np.load(ck)
    p = {k[2:]: z[k] for k in z.files if k.startswith("p/")}
    step = int(z["step"])
    tok = json.load(open(tk))
    c = CFG
    arch = "bitnet-b1.58"

    w = GGUFWriter()
    w.add("general.architecture", T_STR, arch)
    w.add("general.name", T_STR, f"UniBit-TinyStories-{c['dim']}d{c['n_layers']}L (step {step})")
    w.add("general.alignment", T_U32, ALIGN)
    w.add(f"{arch}.context_length", T_U32, 512)
    w.add(f"{arch}.embedding_length", T_U32, c["dim"])
    w.add(f"{arch}.feed_forward_length", T_U32, c["ffn"])
    w.add(f"{arch}.block_count", T_U32, c["n_layers"])
    w.add(f"{arch}.attention.head_count", T_U32, c["n_heads"])
    w.add(f"{arch}.attention.head_count_kv", T_U32, c["n_kv_heads"])
    w.add(f"{arch}.attention.layer_norm_rms_epsilon", T_F32, c["eps"])
    w.add(f"{arch}.rope.freq_base", T_F32, c["theta"])
    w.add(f"{arch}.rope.dimension_count", T_U32, c["dim"] // c["n_heads"])
    w.add(f"{arch}.vocab_size", T_U32, len(tok["tokens"]))
    w.add("tokenizer.ggml.model", T_STR, "gpt2")
    w.add("tokenizer.ggml.pre", T_STR, "llama-bpe")
    w.add_arr("tokenizer.ggml.tokens", T_STR, tok["tokens"])
    types = [1] * len(tok["tokens"])
    types[tok["eot"]] = 3
    w.add_arr("tokenizer.ggml.token_type", T_I32, types)
    w.add_arr("tokenizer.ggml.merges", T_STR, tok["merges"])
    w.add("tokenizer.ggml.bos_token_id", T_U32, tok["eot"])
    w.add("tokenizer.ggml.eos_token_id", T_U32, tok["eot"])

    def f32(name, a):
        w.tensor(name, list(a.shape[::-1]), GGML_F32, a.astype("<f4").tobytes())

    w.tensor("token_embd.weight", [c["dim"], len(tok["tokens"])], GGML_F16,
             p["tok_embd"].astype("<f2").tobytes())
    f32("output_norm.weight", p["output_norm"])
    for l in range(c["n_layers"]):
        b = f"blk.{l}."
        for n in ("attn_norm", "attn_sub_norm", "ffn_norm", "ffn_sub_norm"):
            f32(b + n + ".weight", p[b + n])
        for n in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            mat = p[b + n]
            if n in ("attn_q", "attn_k"):
                mat = norm_to_neox_rows(mat, c["n_heads"] if n == "attn_q" else c["n_kv_heads"])
            data, _, _ = pack_i2s(mat)
            w.tensor(b + n + ".weight", [mat.shape[1], mat.shape[0]], GGML_I2_S, data)
    size = w.write(out)
    print(f"[export] step {step} -> {out} ({size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
