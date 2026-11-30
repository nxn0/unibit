#!/usr/bin/env python3
"""
Train/quantize a compact BitNet b1.58 Transformer and pack it into the
exact I2_S binary format consumed by bitnet_unikernel (UBIT v1).

Architecture matches microsoft/BitNet (gpu/model.py & src/ggml-bitnet-mad.cpp):
  - RMSNorm pre-norm + attn_sub_norm + ffn_sub_norm + final norm
  - BitLinear: ternary {-1, 0, +1} weights packed 4-per-byte in 128-element
    interleaved I2_S blocks + FP32 absmean scale; int8 absmax activation quant
  - GQA attention with RoPE positional embeddings
  - Squared-ReLU gated FeedForward: ffn_sub_norm(relu(x1)^2 * x3)
"""

import os
import struct
import numpy as np

MAGIC = 0x54494255  # "UBIT"
VERSION = 1

DIM = 128
FFN_DIM = 256
N_LAYERS = 2
N_HEADS = 4
N_KV_HEADS = 2
VOCAB_SIZE = 128
MAX_SEQ_LEN = 96
NORM_EPS = 1e-5
ROPE_THETA = 10000.0

HEAD_DIM = DIM // N_HEADS
KV_DIM = N_KV_HEADS * HEAD_DIM
QKV_OUT_DIM = (N_HEADS + 2 * N_KV_HEADS) * HEAD_DIM

CORPUS = [
    "Unikraft: BitNet b1.58 LLM running bare-metal inside a unikernel!\n",
    "BitNet: 1.58-bit ternary weights {-1,0,+1} via x86_64 SSSE3 ASM.\n",
    "Kernel: Booted in QEMU VM with zero Linux or OS overhead.\n",
]


def pack_i2s_weights(w_fp32: np.ndarray):
    """
    Quantize w_fp32 (rows, cols) into BitNet ternary {-1, 0, +1} with absmean
    scale, and pack into BitNet's 128-element interleaved I2_S byte layout.
    Returns (packed_bytes, scale_fp32, dequant_w_fp32).
    """
    rows, cols = w_fp32.shape
    assert cols % 128 == 0
    absmean = float(np.mean(np.abs(w_fp32)))
    scale = max(absmean, 1e-5)
    w_tern = np.clip(np.round(w_fp32 / scale), -1.0, 1.0).astype(np.int32)
    # Map {-1, 0, +1} -> {0, 1, 2}
    q = (w_tern + 1).astype(np.uint8)
    nb = cols // 128
    # Reshape to (rows, nb, 4, 32) so group_idx in [0..3], group_pos in [0..31]
    q_blocks = q.reshape(rows, nb, 4, 32)
    packed = (
        (q_blocks[:, :, 0, :] << 6)
        | (q_blocks[:, :, 1, :] << 4)
        | (q_blocks[:, :, 2, :] << 2)
        | q_blocks[:, :, 3, :]
    ).astype(np.uint8)
    return packed.tobytes(), np.float32(scale), w_tern.astype(np.float32) * np.float32(scale)


def bitlinear_ste(x: np.ndarray, w: np.ndarray):
    """
    BitNet b1.58 forward pass with Straight-Through Estimator:
    - Ternary weight quantization (absmean)
    - Per-token 8-bit absmax activation quantization
    """
    scale_w = max(float(np.mean(np.abs(w))), 1e-5)
    w_q = np.clip(np.round(w / scale_w), -1.0, 1.0) * scale_w
    w_ste = w + (w_q - w)  # STE: value is w_q, gradient flows to w

    absmax = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-5)
    scale_x = 127.0 / absmax
    x_q = np.clip(np.round(x * scale_x), -128.0, 127.0) / scale_x
    x_ste = x + (x_q - x)

    # Keep exact quantized tensors too for deterministic check
    y = x_ste @ w_ste.T
    return y, x_ste, w_ste


def rmsnorm_fwd(x: np.ndarray, w: np.ndarray):
    var = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(var + NORM_EPS)
    return x * inv_rms * w, inv_rms


def rope_apply(vec: np.ndarray, positions: np.ndarray):
    # vec: (T, H, HEAD_DIM)
    T, H, D = vec.shape
    half = D // 2
    j = np.arange(0, D, 2, dtype=np.float32)
    freqs = 1.0 / (ROPE_THETA ** (j / float(D)))
    angles = positions[:, None] * freqs[None, :]  # (T, half)
    c = np.cos(angles)[:, None, :]
    s = np.sin(angles)[:, None, :]
    v0 = vec[:, :, 0::2]
    v1 = vec[:, :, 1::2]
    out = np.empty_like(vec)
    out[:, :, 0::2] = v0 * c - v1 * s
    out[:, :, 1::2] = v0 * s + v1 * c
    return out


class NumpyBitNet:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {}
        self.params["tok_emb"] = (rng.normal(0.0, 0.15, (VOCAB_SIZE, DIM))).astype(np.float32)
        for l in range(N_LAYERS):
            p = f"l{l}."
            self.params[p + "attn_norm"] = np.ones((DIM,), dtype=np.float32)
            self.params[p + "wqkv"] = (rng.normal(0.0, 0.08, (QKV_OUT_DIM, DIM))).astype(np.float32)
            self.params[p + "attn_sub_norm"] = np.ones((DIM,), dtype=np.float32)
            self.params[p + "wo"] = (rng.normal(0.0, 0.08, (DIM, DIM))).astype(np.float32)
            self.params[p + "ffn_norm"] = np.ones((DIM,), dtype=np.float32)
            self.params[p + "w13"] = (rng.normal(0.0, 0.08, (2 * FFN_DIM, DIM))).astype(np.float32)
            self.params[p + "ffn_sub_norm"] = np.ones((FFN_DIM,), dtype=np.float32)
            self.params[p + "w2"] = (rng.normal(0.0, 0.08, (DIM, FFN_DIM))).astype(np.float32)
        self.params["final_norm"] = np.ones((DIM,), dtype=np.float32)
        self.params["lm_head"] = (rng.normal(0.0, 0.08, (VOCAB_SIZE, DIM))).astype(np.float32)

    def forward_and_backward(self, tokens: np.ndarray, targets: np.ndarray, quantized_eval: bool = False):
        T = len(tokens)
        pos = np.arange(T, dtype=np.float32)
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}

        # Helper to select weights (STE quantized vs pure packed I2_S)
        def get_w(name):
            w = self.params[name]
            if quantized_eval:
                _, _, w_dq = pack_i2s_weights(w)
                return w_dq
            scale_w = max(float(np.mean(np.abs(w))), 1e-5)
            return np.clip(np.round(w / scale_w), -1.0, 1.0) * scale_w

        def quant_x(x):
            absmax = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-5)
            scale_x = 127.0 / absmax
            return np.clip(np.round(x * scale_x), -128.0, 127.0) / scale_x

        x = self.params["tok_emb"][tokens].copy()
        cache = []
        inv_sqrt_hd = 1.0 / np.sqrt(float(HEAD_DIM))
        heads_per_group = N_HEADS // N_KV_HEADS
        causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

        for l in range(N_LAYERS):
            p = f"l{l}."
            x_in = x

            # Attention
            an_in = x_in
            an_out, an_inv = rmsnorm_fwd(an_in, self.params[p + "attn_norm"])
            an_q = quant_x(an_out)
            wqkv_q = get_w(p + "wqkv")
            qkv = an_q @ wqkv_q.T

            q_raw = qkv[:, :DIM].reshape(T, N_HEADS, HEAD_DIM)
            k_raw = qkv[:, DIM:DIM + KV_DIM].reshape(T, N_KV_HEADS, HEAD_DIM)
            v_raw = qkv[:, DIM + KV_DIM:].reshape(T, N_KV_HEADS, HEAD_DIM)

            q_rope = rope_apply(q_raw, pos)
            k_rope = rope_apply(k_raw, pos)

            # Expand GQA KV heads
            k_exp = np.repeat(k_rope, heads_per_group, axis=1)  # (T, H, D)
            v_exp = np.repeat(v_raw, heads_per_group, axis=1)   # (T, H, D)

            # Scores: (H, T, T)
            qh = q_rope.transpose(1, 0, 2)
            kh = k_exp.transpose(1, 0, 2)
            vh = v_exp.transpose(1, 0, 2)

            scores = (qh @ kh.transpose(0, 2, 1)) * inv_sqrt_hd + causal_mask[None, :, :]
            scores_max = np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores - scores_max)
            probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            attn_h = probs @ vh  # (H, T, D)
            attn_cat = attn_h.transpose(1, 0, 2).reshape(T, DIM)

            asn_out, asn_inv = rmsnorm_fwd(attn_cat, self.params[p + "attn_sub_norm"])
            asn_q = quant_x(asn_out)
            wo_q = get_w(p + "wo")
            wo_out = asn_q @ wo_q.T
            h = x_in + wo_out

            # FeedForward
            fn_out, fn_inv = rmsnorm_fwd(h, self.params[p + "ffn_norm"])
            fn_q = quant_x(fn_out)
            w13_q = get_w(p + "w13")
            x13 = fn_q @ w13_q.T
            x1 = x13[:, :FFN_DIM]
            x3 = x13[:, FFN_DIM:]
            r1 = np.maximum(x1, 0.0)
            sq_act = (r1 * r1) * x3

            fsn_out, fsn_inv = rmsnorm_fwd(sq_act, self.params[p + "ffn_sub_norm"])
            fsn_q = quant_x(fsn_out)
            w2_q = get_w(p + "w2")
            w2_out = fsn_q @ w2_q.T
            x = h + w2_out

            cache.append((
                x_in, an_in, an_out, an_inv, an_q, wqkv_q,
                q_rope, k_exp, v_exp, probs, attn_cat,
                asn_out, asn_inv, asn_q, wo_q,
                h, fn_out, fn_inv, fn_q, w13_q, x1, x3, r1, sq_act,
                fsn_out, fsn_inv, fsn_q, w2_q
            ))

        final_out, final_inv = rmsnorm_fwd(x, self.params["final_norm"])
        final_q = quant_x(final_out)
        lm_q = get_w("lm_head")
        logits = final_q @ lm_q.T

        if quantized_eval:
            return logits

        # Cross-entropy loss + backprop (STE)
        lmax = np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(logits - lmax)
        probs_lm = exps / np.sum(exps, axis=-1, keepdims=True)
        loss = -np.mean(np.log(np.maximum(probs_lm[np.arange(T), targets], 1e-12)))

        dlogits = probs_lm.copy()
        dlogits[np.arange(T), targets] -= 1.0
        dlogits /= float(T)

        grads["lm_head"] += dlogits.T @ final_q
        dfinal_out = dlogits @ lm_q

        # Backprop final_norm
        dx, grads["final_norm"] = rmsnorm_bwd(dfinal_out, x, self.params["final_norm"], final_inv)

        for l in range(N_LAYERS - 1, -1, -1):
            p = f"l{l}."
            (
                x_in, an_in, an_out, an_inv, an_q, wqkv_q,
                q_rope, k_exp, v_exp, probs, attn_cat,
                asn_out, asn_inv, asn_q, wo_q,
                h, fn_out, fn_inv, fn_q, w13_q, x1, x3, r1, sq_act,
                fsn_out, fsn_inv, fsn_q, w2_q
            ) = cache[l]

            # Residual around FFN
            dh = dx.copy()
            grads[p + "w2"] += dx.T @ fsn_q
            dfsn_out = dx @ w2_q
            dsq_act, d_fsn = rmsnorm_bwd(dfsn_out, sq_act, self.params[p + "ffn_sub_norm"], fsn_inv)
            grads[p + "ffn_sub_norm"] += d_fsn

            dx3 = dsq_act * (r1 * r1)
            dx1 = dsq_act * x3 * (2.0 * r1) * (x1 > 0.0)
            dx13 = np.concatenate([dx1, dx3], axis=-1)

            grads[p + "w13"] += dx13.T @ fn_q
            dfn_out = dx13 @ w13_q
            dh_fn, d_fn = rmsnorm_bwd(dfn_out, h, self.params[p + "ffn_norm"], fn_inv)
            grads[p + "ffn_norm"] += d_fn
            dh = dh + dh_fn

            # Residual around Attention
            dx_prev = dh.copy()
            grads[p + "wo"] += dh.T @ asn_q
            dasn_out = dh @ wo_q
            dattn_cat, d_asn = rmsnorm_bwd(dasn_out, attn_cat, self.params[p + "attn_sub_norm"], asn_inv)
            grads[p + "attn_sub_norm"] += d_asn

            dattn_h = dattn_cat.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
            qh = q_rope.transpose(1, 0, 2)
            kh = k_exp.transpose(1, 0, 2)
            vh = v_exp.transpose(1, 0, 2)

            dprobs = dattn_h @ vh.transpose(0, 2, 1)
            dvh = probs.transpose(0, 2, 1) @ dattn_h

            # Softmax backward
            sum_dp = np.sum(dprobs * probs, axis=-1, keepdims=True)
            dscores = probs * (dprobs - sum_dp) * inv_sqrt_hd

            dqh = dscores @ kh
            dkh = dscores.transpose(0, 2, 1) @ qh

            dq_rope = dqh.transpose(1, 0, 2)
            dk_exp = dkh.transpose(1, 0, 2)
            dv_exp = dvh.transpose(1, 0, 2)

            # Sum GQA gradients across group heads
            dk_rope = dk_exp.reshape(T, N_KV_HEADS, heads_per_group, HEAD_DIM).sum(axis=2)
            dv_raw = dv_exp.reshape(T, N_KV_HEADS, heads_per_group, HEAD_DIM).sum(axis=2)

            dq_raw = rope_bwd(dq_rope, pos)
            dk_raw = rope_bwd(dk_rope, pos)

            dqkv = np.concatenate([
                dq_raw.reshape(T, DIM),
                dk_raw.reshape(T, KV_DIM),
                dv_raw.reshape(T, KV_DIM),
            ], axis=-1)

            grads[p + "wqkv"] += dqkv.T @ an_q
            dan_out = dqkv @ wqkv_q
            dx_an, d_an = rmsnorm_bwd(dan_out, an_in, self.params[p + "attn_norm"], an_inv)
            grads[p + "attn_norm"] += d_an
            dx = dx_prev + dx_an

        np.add.at(grads["tok_emb"], tokens, dx)
        return loss, grads


def rmsnorm_bwd(dout, x, w, inv_rms):
    n = float(x.shape[-1])
    dw = np.sum(dout * x * inv_rms, axis=0)
    dx_norm = dout * w
    mean_dot = np.sum(dx_norm * x, axis=-1, keepdims=True) * (inv_rms * inv_rms) / n
    dx = (dx_norm - x * mean_dot) * inv_rms
    return dx, dw


def rope_bwd(dvec, positions):
    T, H, D = dvec.shape
    j = np.arange(0, D, 2, dtype=np.float32)
    freqs = 1.0 / (ROPE_THETA ** (j / float(D)))
    angles = positions[:, None] * freqs[None, :]
    c = np.cos(angles)[:, None, :]
    s = np.sin(angles)[:, None, :]
    g0 = dvec[:, :, 0::2]
    g1 = dvec[:, :, 1::2]
    out = np.empty_like(dvec)
    out[:, :, 0::2] = g0 * c + g1 * s
    out[:, :, 1::2] = -g0 * s + g1 * c
    return out


def train_and_export(out_path: str):
    model = NumpyBitNet(seed=1337)
    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(v) for k, v in model.params.items()}

    lr = 0.02
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    sequences = [
        (np.array([ord(c) for c in s[:-1]], dtype=np.int32),
         np.array([ord(c) for c in s[1:]], dtype=np.int32))
        for s in CORPUS
    ]

    for step in range(1, 321):
        cur_lr = lr * (0.3 if step > 180 else (0.6 if step > 120 else 1.0))
        total_loss = 0.0
        agg_grads = {k: np.zeros_like(val) for k, val in model.params.items()}
        for toks, tgts in sequences:
            loss, grads = model.forward_and_backward(toks, tgts, quantized_eval=False)
            total_loss += loss
            for k in agg_grads:
                agg_grads[k] += grads[k] / len(sequences)

        for k in model.params:
            g = np.clip(agg_grads[k], -1.0, 1.0)
            m[k] = beta1 * m[k] + (1.0 - beta1) * g
            v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
            m_hat = m[k] / (1.0 - beta1 ** step)
            v_hat = v[k] / (1.0 - beta2 ** step)
            model.params[k] -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        if step % 45 == 0 or step == 1:
            print(f"step {step:3d}: loss={total_loss / len(sequences):.4f}")

        if step > 100 and (total_loss / len(sequences)) < 0.005:
            print(f"step {step:3d}: converged loss={total_loss / len(sequences):.4f}")
            break

    # Verify quantized autoregressive generation with exact I2_S weights
    print("\n--- Quantized I2_S Verification ---")
    for s in CORPUS:
        prompt = s.split(":")[0] + ":"
        toks = [ord(c) for c in prompt]
        for _ in range(len(s) - len(prompt)):
            logits = model.forward_and_backward(np.array(toks, dtype=np.int32), None, quantized_eval=True)
            nxt = int(np.argmax(logits[-1]))
            toks.append(nxt)
            if nxt == ord("\n"):
                break
        decoded = "".join(chr(t) for t in toks)
        print(f"Generated: {decoded!r}")

    # Serialize binary UBIT v1 format
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    header = struct.pack(
        "<IIIIIIIIIffI",
        MAGIC, VERSION, DIM, FFN_DIM, N_LAYERS, N_HEADS, N_KV_HEADS,
        VOCAB_SIZE, MAX_SEQ_LEN, NORM_EPS, ROPE_THETA, 0
    )

    chunks = [header]
    chunks.append(model.params["tok_emb"].astype("<f4").tobytes())

    def append_bitlinear(name):
        qbytes, scale, _ = pack_i2s_weights(model.params[name])
        chunks.append(qbytes)
        chunks.append(struct.pack("<f", float(scale)))

    for l in range(N_LAYERS):
        p = f"l{l}."
        chunks.append(model.params[p + "attn_norm"].astype("<f4").tobytes())
        append_bitlinear(p + "wqkv")
        chunks.append(model.params[p + "attn_sub_norm"].astype("<f4").tobytes())
        append_bitlinear(p + "wo")
        chunks.append(model.params[p + "ffn_norm"].astype("<f4").tobytes())
        append_bitlinear(p + "w13")
        chunks.append(model.params[p + "ffn_sub_norm"].astype("<f4").tobytes())
        append_bitlinear(p + "w2")

    chunks.append(model.params["final_norm"].astype("<f4").tobytes())
    append_bitlinear("lm_head")

    blob = b"".join(chunks)
    with open(out_path, "wb") as f:
        f.write(blob)
    print(f"\nWrote {len(blob)} bytes to {out_path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(script_dir, "..", "assets", "bitnet_model.bin")
    train_and_export(os.path.abspath(out))
