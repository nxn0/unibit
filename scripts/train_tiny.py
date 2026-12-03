#!/usr/bin/env python3
"""
Train a tiny BitNet b1.58 language model on TinyStories with pure numpy.

Architecture == microsoft/BitNet-b1.58-2B-4T (llama.cpp arch "bitnet-b1.58"):
  x = tok_embd[t]
  per layer:
    h  = rmsnorm(x) * attn_norm
    q,k,v = BitLinear(h)                 (ternary absmean W, int8 absmax act, STE)
    q,k = RoPE (NORM / adjacent pairs)   GQA attention, causal
    a  = rmsnorm(attn) * attn_sub_norm
    x += BitLinear_o(a)
    h  = rmsnorm(x) * ffn_norm
    f  = relu(BitLinear_gate(h))^2 * BitLinear_up(h)
    f  = rmsnorm(f) * ffn_sub_norm
    x += BitLinear_down(f)
  logits = (rmsnorm(x) * output_norm) @ tok_embd^T   (tied, full precision)

  python3 scripts/train_tiny.py [--steps N] [--resume] [--gradcheck]

Fine-tuning (start from a trained checkpoint, fresh optimizer, own output dir):
  python3 scripts/train_tiny.py --init models/tiny/ckpt.npz \
      --data models/tiny_ft/ids.npy --out models/tiny_ft --steps 3000 --lr 1e-3
"""
import argparse
import os
import signal
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "models", "tiny")

CFG = dict(dim=256, n_layers=4, n_heads=4, n_kv_heads=2, ffn=640, vocab=2048,
           seq=128, batch=16, eps=1e-5, theta=10000.0)

F = np.float32


# ----------------------------------------------------------------- primitives
def quant_w(w):
    s = max(float(np.mean(np.abs(w))), 1e-5)
    return (np.clip(np.round(w / s), -1, 1) * s).astype(F)


def quant_a(x):
    amax = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-5)
    s = 127.0 / amax
    return (np.clip(np.round(x * s), -128, 127) / s).astype(F)


def rms_fwd(x, w, eps):
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * inv * w).astype(F), inv.astype(F)


def rms_bwd(dy, x, w, inv):
    n = x.shape[-1]
    dw = np.sum(dy * x * inv, axis=tuple(range(x.ndim - 1)))
    g = dy * w
    dot = np.sum(g * x, axis=-1, keepdims=True)
    dx = inv * g - x * (inv ** 3) * dot / n
    return dx.astype(F), dw.astype(F)


def rope_tables(T, D, theta):
    j = np.arange(0, D, 2, dtype=np.float64)
    freqs = 1.0 / (theta ** (j / D))
    ang = np.arange(T, dtype=np.float64)[:, None] * freqs[None, :]
    return np.cos(ang).astype(F), np.sin(ang).astype(F)


def rope(x, c, s, inverse=False):
    # x: (B, H, T, D); pairs (0,1),(2,3)...
    if inverse:
        s = -s
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


# ---------------------------------------------------------------------- model
def init_params(cfg, seed=1234):
    rng = np.random.default_rng(seed)
    D, Fd, V = cfg["dim"], cfg["ffn"], cfg["vocab"]
    hd = D // cfg["n_heads"]
    kvd = cfg["n_kv_heads"] * hd
    std = 0.02
    proj_std = 0.02 / np.sqrt(2 * cfg["n_layers"])
    p = {"tok_embd": rng.normal(0, std, (V, D)).astype(F),
         "output_norm": np.ones(D, F)}
    for l in range(cfg["n_layers"]):
        b = f"blk.{l}."
        p[b + "attn_norm"] = np.ones(D, F)
        p[b + "attn_q"] = rng.normal(0, std, (D, D)).astype(F)
        p[b + "attn_k"] = rng.normal(0, std, (kvd, D)).astype(F)
        p[b + "attn_v"] = rng.normal(0, std, (kvd, D)).astype(F)
        p[b + "attn_sub_norm"] = np.ones(D, F)
        p[b + "attn_output"] = rng.normal(0, proj_std, (D, D)).astype(F)
        p[b + "ffn_norm"] = np.ones(D, F)
        p[b + "ffn_gate"] = rng.normal(0, std, (Fd, D)).astype(F)
        p[b + "ffn_up"] = rng.normal(0, std, (Fd, D)).astype(F)
        p[b + "ffn_sub_norm"] = np.ones(Fd, F)
        p[b + "ffn_down"] = rng.normal(0, proj_std, (D, Fd)).astype(F)
    return p


def forward_backward(p, cfg, tokens, targets, quant=True, need_grad=True):
    B, T = tokens.shape
    D, H, KV = cfg["dim"], cfg["n_heads"], cfg["n_kv_heads"]
    hd = D // H
    rep = H // KV
    eps = cfg["eps"]
    qw = quant_w if quant else (lambda w: w)
    qa = quant_a if quant else (lambda x: x)
    c, s = rope_tables(T, hd, cfg["theta"])
    mask = np.triu(np.full((T, T), -1e9, F), k=1)
    scale = F(1.0 / np.sqrt(hd))

    def mm(a, w):  # (..., K) @ (K, N) as one big 2-D GEMM
        return (a.reshape(-1, a.shape[-1]) @ w).reshape(a.shape[:-1] + (w.shape[-1],))

    def lin(x, name):
        xq = qa(x)
        wq = qw(p[name])
        return mm(xq, wq.T), (xq, wq)

    x = p["tok_embd"][tokens]
    caches = []
    for l in range(cfg["n_layers"]):
        b = f"blk.{l}."
        x_in = x
        h, inv1 = rms_fwd(x_in, p[b + "attn_norm"], eps)
        q, cq = lin(h, b + "attn_q")
        k, ck = lin(h, b + "attn_k")
        v, cv = lin(h, b + "attn_v")
        q = rope(q.reshape(B, T, H, hd).transpose(0, 2, 1, 3), c, s)
        k = rope(k.reshape(B, T, KV, hd).transpose(0, 2, 1, 3), c, s)
        v = v.reshape(B, T, KV, hd).transpose(0, 2, 1, 3)
        ke = np.repeat(k, rep, axis=1)
        ve = np.repeat(v, rep, axis=1)
        sc = (q @ ke.transpose(0, 1, 3, 2)) * scale + mask
        sc = sc - sc.max(-1, keepdims=True)
        pr = np.exp(sc)
        pr /= pr.sum(-1, keepdims=True)
        att = (pr @ ve).transpose(0, 2, 1, 3).reshape(B, T, D)
        a, inv2 = rms_fwd(att, p[b + "attn_sub_norm"], eps)
        o, co = lin(a, b + "attn_output")
        x_mid = x_in + o
        h2, inv3 = rms_fwd(x_mid, p[b + "ffn_norm"], eps)
        g, cg = lin(h2, b + "ffn_gate")
        u, cu = lin(h2, b + "ffn_up")
        r = np.maximum(g, 0)
        f = r * r * u
        fn, inv4 = rms_fwd(f, p[b + "ffn_sub_norm"], eps)
        dn, cd = lin(fn, b + "ffn_down")
        x = x_mid + dn
        caches.append((x_in, h, inv1, cq, ck, cv, q, ke, ve, pr, att, a, inv2, co,
                       x_mid, h2, inv3, cg, cu, g, u, r, f, fn, inv4, cd))

    xf, invf = rms_fwd(x, p["output_norm"], eps)
    logits = mm(xf, p["tok_embd"].T)
    if targets is None:
        return logits
    lm = logits - logits.max(-1, keepdims=True)
    ex = np.exp(lm)
    probs = ex / ex.sum(-1, keepdims=True)
    flat_p = probs.reshape(B * T, -1)
    tf = targets.reshape(-1)
    loss = float(-np.mean(np.log(np.maximum(flat_p[np.arange(B * T), tf], 1e-12))))
    if not need_grad:
        return loss, None

    gr = {k: np.zeros_like(v) for k, v in p.items()}
    dlog = flat_p.copy()
    dlog[np.arange(B * T), tf] -= 1.0
    dlog = (dlog / (B * T)).astype(F).reshape(B, T, -1)
    gr["tok_embd"] += dlog.reshape(B * T, -1).T @ xf.reshape(B * T, D)
    dxf = mm(dlog, p["tok_embd"])
    dx, gr["output_norm"] = rms_bwd(dxf, x, p["output_norm"], invf)

    def lin_bwd(dy, cache, name):
        xq, wq = cache
        gr[name] += dy.reshape(-1, dy.shape[-1]).T @ xq.reshape(-1, xq.shape[-1])
        return mm(dy, wq)

    for l in range(cfg["n_layers"] - 1, -1, -1):
        b = f"blk.{l}."
        (x_in, h, inv1, cq, ck, cv, q, ke, ve, pr, att, a, inv2, co,
         x_mid, h2, inv3, cg, cu, g, u, r, f, fn, inv4, cd) = caches[l]
        # FFN
        dfn = lin_bwd(dx, cd, b + "ffn_down")
        df, dw = rms_bwd(dfn, f, p[b + "ffn_sub_norm"], inv4)
        gr[b + "ffn_sub_norm"] += dw
        du = df * r * r
        dg = df * u * 2 * r
        dh2 = lin_bwd(dg, cg, b + "ffn_gate") + lin_bwd(du, cu, b + "ffn_up")
        dxm, dw = rms_bwd(dh2, x_mid, p[b + "ffn_norm"], inv3)
        gr[b + "ffn_norm"] += dw
        dx_mid = dx + dxm
        # attention
        da = lin_bwd(dx_mid, co, b + "attn_output")
        datt, dw = rms_bwd(da, att, p[b + "attn_sub_norm"], inv2)
        gr[b + "attn_sub_norm"] += dw
        datt = datt.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        dpr = datt @ ve.transpose(0, 1, 3, 2)
        dve = pr.transpose(0, 1, 3, 2) @ datt
        dsc = pr * (dpr - np.sum(dpr * pr, -1, keepdims=True)) * scale
        dq = dsc @ ke
        dke = dsc.transpose(0, 1, 3, 2) @ q
        dk = dke.reshape(B, KV, rep, T, hd).sum(2)
        dv = dve.reshape(B, KV, rep, T, hd).sum(2)
        dq = rope(dq, c, s, inverse=True).transpose(0, 2, 1, 3).reshape(B, T, D)
        dk = rope(dk, c, s, inverse=True).transpose(0, 2, 1, 3).reshape(B, T, -1)
        dv = dv.transpose(0, 2, 1, 3).reshape(B, T, -1)
        dh = (lin_bwd(dq, cq, b + "attn_q") + lin_bwd(dk, ck, b + "attn_k") +
              lin_bwd(dv, cv, b + "attn_v"))
        dxi, dw = rms_bwd(dh, x_in, p[b + "attn_norm"], inv1)
        gr[b + "attn_norm"] += dw
        dx = dx_mid + dxi
    np.add.at(gr["tok_embd"], tokens.reshape(-1), dx.reshape(B * T, D))
    return loss, gr


# ------------------------------------------------------------------ utilities
def gradcheck():
    cfg = dict(CFG, dim=16, n_layers=2, n_heads=4, n_kv_heads=2, ffn=24, vocab=32, seq=6, batch=2)
    global F
    F = np.float64
    p = {k: v.astype(np.float64) for k, v in init_params(cfg, 7).items()}
    for k in p:
        if k.endswith("norm"):
            p[k] = p[k] + np.random.default_rng(3).normal(0, 0.1, p[k].shape)
        else:
            p[k] = p[k] * 20
    rng = np.random.default_rng(0)
    toks = rng.integers(0, 32, (2, 6))
    tg = rng.integers(0, 32, (2, 6))
    _, g = forward_backward(p, cfg, toks, tg, quant=False)
    worst = 0.0
    for k in p:
        idx = tuple(rng.integers(0, s) for s in p[k].shape)
        old = p[k][idx]
        p[k][idx] = old + 1e-6
        lp, _ = forward_backward(p, cfg, toks, tg, quant=False, need_grad=False)
        p[k][idx] = old - 1e-6
        lm, _ = forward_backward(p, cfg, toks, tg, quant=False, need_grad=False)
        p[k][idx] = old
        num = (lp - lm) / 2e-6
        rel = abs(num - g[k][idx]) / max(1e-8, abs(num) + abs(g[k][idx]))
        worst = max(worst, rel)
        print(f"{k:24s} num={num:+.6e} ana={g[k][idx]:+.6e} rel={rel:.2e}")
    print("worst rel err", worst)


def sample(p, cfg, eot, n=80, prompt=None, temp=0.0):
    toks = [eot] + (prompt or [])
    for _ in range(n):
        ctx = np.array([toks[-cfg["seq"]:]])
        lg = forward_backward(p, cfg, ctx, None)[0, -1]
        if temp <= 0:
            nx = int(np.argmax(lg))
        else:
            pr = np.exp((lg - lg.max()) / temp)
            nx = int(np.random.choice(len(pr), p=pr / pr.sum()))
        if nx == eot:
            break
        toks.append(nx)
    return toks[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gradcheck", action="store_true")
    ap.add_argument("--data", help="token ids .npy (default: <out>/ids.npy)")
    ap.add_argument("--out", default=OUT, help="checkpoint directory")
    ap.add_argument("--init", help="start from this checkpoint's weights (fine-tune)")
    ap.add_argument("--warm", type=int, default=150)
    ap.add_argument("--prompt", action="append",
                    help="sample prompt at each checkpoint (repeatable)")
    args = ap.parse_args()
    if args.gradcheck:
        gradcheck()
        return

    import sys
    sys.path.insert(0, HERE)
    from bpe import Tokenizer
    tk = Tokenizer(os.path.join(OUT, "tok.json"))
    os.makedirs(args.out, exist_ok=True)
    data = np.load(args.data or os.path.join(args.out, "ids.npy")).astype(np.int64)
    n_val = 100_000
    train, val = data[:-n_val], data[-n_val:]
    cfg = CFG
    B, T = cfg["batch"], cfg["seq"]
    ck = os.path.join(args.out, "ckpt.npz")
    p = init_params(cfg)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    step0 = 0
    if args.resume and os.path.exists(ck):
        z = np.load(ck)
        for k in p:
            p[k] = z["p/" + k]
            m[k] = z["m/" + k]
            v2[k] = z["v/" + k]
        step0 = int(z["step"])
        print(f"[train] resumed at step {step0}")
    elif args.init:
        z = np.load(args.init)
        for k in p:
            p[k] = z["p/" + k]
        print(f"[train] fine-tuning from {args.init} (step {int(z['step'])})")

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *a: stop.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *a: stop.__setitem__("flag", True))

    def save(step):
        d = {"step": np.array(step)}
        for k in p:
            d["p/" + k] = p[k]
            d["m/" + k] = m[k]
            d["v/" + k] = v2[k]
        np.savez(ck + ".tmp.npz", **d)
        os.replace(ck + ".tmp.npz", ck)

    rng = np.random.default_rng(step0 + 99)
    warm, total = args.warm, args.steps
    b1, b2 = 0.9, 0.95
    t0 = time.time()
    ema = None
    for step in range(step0, total):
        lr = args.lr * min(1.0, (step + 1) / warm)
        if step >= warm:
            prog = (step - warm) / max(1, total - warm)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * prog)))
        ix = rng.integers(0, len(train) - T - 1, B)
        xb = np.stack([train[i:i + T] for i in ix])
        yb = np.stack([train[i + 1:i + T + 1] for i in ix])
        loss, g = forward_backward(p, cfg, xb, yb)
        gn = np.sqrt(sum(float(np.sum(x * x)) for x in g.values()))
        clip = min(1.0, 1.0 / (gn + 1e-6))
        for k in p:
            gk = g[k] * clip
            m[k] = b1 * m[k] + (1 - b1) * gk
            v2[k] = b2 * v2[k] + (1 - b2) * gk * gk
            mh = m[k] / (1 - b1 ** (step + 1))
            vh = v2[k] / (1 - b2 ** (step + 1))
            upd = mh / (np.sqrt(vh) + 1e-8)
            if p[k].ndim == 2:
                upd = upd + 0.01 * p[k]
            p[k] = (p[k] - lr * upd).astype(F)
        ema = loss if ema is None else 0.98 * ema + 0.02 * loss
        if step % 20 == 0:
            dt = time.time() - t0
            print(f"[train] step {step:5d} loss {loss:.3f} ema {ema:.3f} lr {lr:.2e} "
                  f"gn {gn:.2f} {dt:.0f}s", flush=True)
        if (step + 1) % 200 == 0 or stop["flag"] or step + 1 == total:
            save(step + 1)
            vi = np.random.default_rng(0).integers(0, len(val) - T - 1, 8)
            vl, _ = forward_backward(p, cfg, np.stack([val[i:i + T] for i in vi]),
                                     np.stack([val[i + 1:i + T + 1] for i in vi]),
                                     need_grad=False)
            print(f"[train] ckpt step {step + 1} val {vl:.3f}", flush=True)
            for pr in args.prompt or ["Once upon a time"]:
                out = sample(p, cfg, tk.eot, 60, tk.encode(pr.encode()))
                print("[sample]", repr(tk.decode(out)), flush=True)
        if stop["flag"]:
            break


if __name__ == "__main__":
    main()
