/* nn/bitnet.c - BitNet b1.58 forward pass, dependency-free C11
 *
 *   x = token_embd[t]
 *   for each layer:
 *     h = RMSNorm(x) * attn_norm
 *     q,k,v = BitLinear(h)       (int8 absmax activations x I2_S ternary weights)
 *     RoPE(q,k) ; GQA causal attention over the static KV cache
 *     x += BitLinear_o(RMSNorm(attn) * attn_sub_norm)
 *     h = RMSNorm(x) * ffn_norm
 *     f = relu(BitLinear_gate(h))^2 * BitLinear_up(h)
 *     x += BitLinear_down(RMSNorm(f) * ffn_sub_norm)
 *   logits = int8(RMSNorm(x) * output_norm) . int8(output | token_embd)
 *
 * BitLinear is exactly llama.cpp/BitNet's I2_S path:
 *   y_r = (sum_i code_ri * q_i - sum_i q_i) * (amax/127) * w_scale
 * where code in {0,1,2} encodes {-1,0,+1}: the inner loop is pure integer
 * pmaddubsw/pmaddwd work in arch/x86_64/simd.S.
 */
#include "bitnet.h"
#include "ops.h"
#include "kplat.h"

/* ---------------------------------------------------------------- fp16 */
static float *g_f16_lut;    /* 65536-entry half -> float table */

static float half_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F, man = h & 0x3FF, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) {
                man <<= 1;
                exp--;
            }
            man &= 0x3FF;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    union { uint32_t u; float f; } v = { bits };
    return v.f;
}

static void f16_init(void)
{
    if (g_f16_lut)
        return;
    g_f16_lut = kplat_alloc_raw(65536 * sizeof(float));   /* every entry written below */
    for (uint32_t i = 0; i < 65536; i++)
        g_f16_lut[i] = half_to_float((uint16_t)i);
}

static void emb_row(const bitnet_t *m, int tok, float *out)
{
    if (m->emb_f32) {
        memcpy(out, m->emb_f32 + (size_t)tok * m->dim, sizeof(float) * (size_t)m->dim);
    } else {
        const uint16_t *r = m->emb_f16 + (size_t)tok * m->dim;
        for (int i = 0; i < m->dim; i++)
            out[i] = g_f16_lut[r[i]];
    }
}

/* ------------------------------------------------------------- loading */
static int get_bitlinear(bitnet_t *m, const char *name, int rows, int cols, bitlinear_t *bl)
{
    const gguf_tensor_t *t = gguf_tensor(&m->gguf, name);
    if (!t) {
        kplat_log("[bitnet] missing tensor %s\n", name);
        return -1;
    }
    if (t->type != GGML_I2_S) {
        kplat_log("[bitnet] tensor %s has type %u, expected I2_S (36)\n", name, t->type);
        return -1;
    }
    if ((int)t->ne[0] != cols || (int)t->ne[1] != rows) {
        kplat_log("[bitnet] tensor %s shape %lux%lu, expected %dx%d\n", name, t->ne[0],
                  t->ne[1], cols, rows);
        return -1;
    }
    if (!gguf_tensor_fits(&m->gguf, t, (uint64_t)rows * cols / 4 + sizeof(float))) {
        kplat_log("[bitnet] tensor %s truncated\n", name);
        return -1;
    }
    bl->w = t->data;
    bl->rows = rows;
    bl->cols = cols;
    memcpy(&bl->scale, t->data + (size_t)rows * cols / 4, sizeof(float));
    return 0;
}

static const float *get_f32(bitnet_t *m, const char *name, int n)
{
    const gguf_tensor_t *t = gguf_tensor(&m->gguf, name);
    if (!t || t->type != GGML_F32 || (int)(t->ne[0] * t->ne[1]) != n ||
        !gguf_tensor_fits(&m->gguf, t, (uint64_t)n * sizeof(float))) {
        kplat_log("[bitnet] missing/invalid f32 tensor %s\n", name);
        return 0;
    }
    return (const float *)t->data;
}

static uint64_t hp(bitnet_t *m, const char *suffix, uint64_t def)
{
    char key[96];
    k_snprintf(key, sizeof(key), "%s.%s", m->arch, suffix);
    return gguf_u64(&m->gguf, key, def);
}

static float hpf(bitnet_t *m, const char *suffix, float def)
{
    char key[96];
    k_snprintf(key, sizeof(key), "%s.%s", m->arch, suffix);
    return gguf_f32(&m->gguf, key, def);
}

/* quantize an f16/f32 [rows][cols] matrix to int8 rows + per-row scale.
 * Runs in parallel on the AP stacks (128 KiB), so f16 rows are converted in
 * LM_CHUNK pieces instead of a whole-row float buffer.  Bit-identical to
 * op_quant_act() on the converted row: |half| is monotonic in (h & 0x7FFF)
 * for finite values, so the absmax is found on the raw halves, and the
 * quantizer is elementwise. */
#define LM_MAX_DIM 8192
#define LM_CHUNK 1024
typedef struct {
    bitnet_t *m;
    const void *src;
    int is_f16;
} lmb_job_t;

static void lm_build_rows(void *ctx, int64_t r0, int64_t r1)
{
    const lmb_job_t *j = ctx;
    bitnet_t *m = j->m;
    const int D = m->dim;
    float buf[LM_CHUNK] __attribute__((aligned(64)));
    for (int64_t r = r0; r < r1; r++) {
        int8_t *q = m->lm_q + (size_t)r * D;
        if (!j->is_f16) {
            int32_t sum;
            m->lm_scale[r] = op_quant_act(q, (const float *)j->src + (size_t)r * D, D, &sum);
            continue;
        }
        const uint16_t *h = (const uint16_t *)j->src + (size_t)r * D;
        uint16_t hmax = 0;
        for (int i = 0; i < D; i++) {
            uint16_t a = h[i] & 0x7FFF;
            hmax = a > hmax ? a : hmax;
        }
        float amax = g_f16_lut[hmax];
        if (amax < 1e-5f)
            amax = 1e-5f;
        const float s = 127.0f / amax;
        for (int c0 = 0; c0 < D; c0 += LM_CHUNK) {
            const int n = D - c0 < LM_CHUNK ? D - c0 : LM_CHUNK;
            for (int i = 0; i < n; i++)
                buf[i] = g_f16_lut[h[c0 + i]];
            g_ops.quant_i8(q + c0, buf, s, n);
        }
        m->lm_scale[r] = amax / 127.0f;
    }
}

static void build_lm_head(bitnet_t *m, const void *src, int is_f16)
{
    /* every row is fully written by lm_build_rows: no zero-fill */
    m->lm_q = kplat_alloc_raw((size_t)m->vocab * m->dim);
    m->lm_scale = kplat_alloc_raw(sizeof(float) * (size_t)m->vocab);
    lmb_job_t j = { m, src, is_f16 };
    kplat_parallel_for(m->vocab, 256, lm_build_rows, &j);
}

int bitnet_load(bitnet_t *m, const uint8_t *blob, size_t size, int n_ctx)
{
    memset(m, 0, sizeof(*m));
    int rc = gguf_open(&m->gguf, blob, size);
    if (rc) {
        kplat_log("[bitnet] GGUF parse error %d\n", rc);
        return -1;
    }
    uint32_t al = 0;
    const char *arch = gguf_str(&m->gguf, "general.architecture", &al);
    if (!arch || al >= sizeof(m->arch)) {
        kplat_log("[bitnet] no general.architecture\n");
        return -1;
    }
    memcpy(m->arch, arch, al);
    m->arch[al] = 0;
    if (strncmp(m->arch, "bitnet", 6) != 0) {
        kplat_log("[bitnet] unsupported architecture '%s'\n", m->arch);
        return -1;
    }
    uint32_t nl = 0;
    const char *nm = gguf_str(&m->gguf, "general.name", &nl);
    if (nm) {
        if (nl >= sizeof(m->name))
            nl = sizeof(m->name) - 1;
        memcpy(m->name, nm, nl);
        m->name[nl] = 0;
    } else {
        memcpy(m->name, m->arch, al + 1);
    }

    m->dim = (int)hp(m, "embedding_length", 0);
    m->ffn = (int)hp(m, "feed_forward_length", 0);
    m->n_layers = (int)hp(m, "block_count", 0);
    m->n_heads = (int)hp(m, "attention.head_count", 0);
    m->n_kv_heads = (int)hp(m, "attention.head_count_kv", (uint64_t)m->n_heads);
    m->n_ctx_train = (int)hp(m, "context_length", 2048);
    m->eps = hpf(m, "attention.layer_norm_rms_epsilon", 1e-5f);
    m->theta = hpf(m, "rope.freq_base", 10000.0f);
    if (!m->dim || !m->ffn || !m->n_layers || !m->n_heads || !m->n_kv_heads) {
        kplat_log("[bitnet] incomplete hyper-parameters\n");
        return -1;
    }
    m->head_dim = m->dim / m->n_heads;
    m->kv_dim = m->head_dim * m->n_kv_heads;
    if (m->dim % 128 || m->ffn % 128 || m->head_dim % 16 || m->n_heads % m->n_kv_heads ||
        m->dim > LM_MAX_DIM) {
        kplat_log("[bitnet] unsupported shape dim=%d ffn=%d head_dim=%d\n", m->dim, m->ffn,
                  m->head_dim);
        return -1;
    }
    m->n_ctx = n_ctx > 0 ? n_ctx : m->n_ctx_train;
    if (m->n_ctx > m->n_ctx_train)
        m->n_ctx = m->n_ctx_train;

    if (tok_load(&m->tok, &m->gguf))
        return -1;
    m->vocab = (int)m->tok.n_vocab;

    f16_init();
    const gguf_tensor_t *te = gguf_tensor(&m->gguf, "token_embd.weight");
    if (!te || te->ne[0] != (uint64_t)m->dim || te->ne[1] != (uint64_t)m->vocab ||
        (te->type != GGML_F16 && te->type != GGML_F32) ||
        !gguf_tensor_fits(&m->gguf, te, (uint64_t)m->dim * m->vocab *
                                            (te->type == GGML_F16 ? 2 : 4))) {
        kplat_log("[bitnet] token_embd.weight must be F16/F32 [%d x %d]\n", m->dim, m->vocab);
        return -1;
    }
    if (te->type == GGML_F16)
        m->emb_f16 = (const uint16_t *)te->data;
    else
        m->emb_f32 = (const float *)te->data;
    if (!(m->out_norm = get_f32(m, "output_norm.weight", m->dim)))
        return -1;

    m->L = kplat_alloc(sizeof(bn_layer_t) * (size_t)m->n_layers);
    for (int l = 0; l < m->n_layers; l++) {
        bn_layer_t *L = &m->L[l];
        char n[64];
#define F32T(field, nm_, cnt)                                        \
        k_snprintf(n, sizeof(n), "blk.%d." nm_ ".weight", l);        \
        if (!(L->field = get_f32(m, n, cnt)))                        \
            return -1;
#define BLT(field, nm_, r, c)                                        \
        k_snprintf(n, sizeof(n), "blk.%d." nm_ ".weight", l);        \
        if (get_bitlinear(m, n, r, c, &L->field))                    \
            return -1;
        F32T(attn_norm, "attn_norm", m->dim)
        F32T(attn_sub_norm, "attn_sub_norm", m->dim)
        F32T(ffn_norm, "ffn_norm", m->dim)
        F32T(ffn_sub_norm, "ffn_sub_norm", m->ffn)
        BLT(wq, "attn_q", m->dim, m->dim)
        BLT(wk, "attn_k", m->kv_dim, m->dim)
        BLT(wv, "attn_v", m->kv_dim, m->dim)
        BLT(wo, "attn_output", m->dim, m->dim)
        BLT(gate, "ffn_gate", m->ffn, m->dim)
        BLT(up, "ffn_up", m->ffn, m->dim)
        BLT(down, "ffn_down", m->dim, m->ffn)
#undef F32T
#undef BLT
    }

    /* output head: separate output.weight if present, else tied embeddings */
    const gguf_tensor_t *to = gguf_tensor(&m->gguf, "output.weight");
    if (to && to->type == GGML_I2_S) {
        if (get_bitlinear(m, "output.weight", m->vocab, m->dim, &m->out_i2s))
            return -1;
    } else if (to && (to->type == GGML_F16 || to->type == GGML_F32)) {
        if (to->ne[0] != (uint64_t)m->dim || to->ne[1] != (uint64_t)m->vocab ||
            !gguf_tensor_fits(&m->gguf, to, (uint64_t)m->dim * m->vocab *
                                                (to->type == GGML_F16 ? 2 : 4))) {
            kplat_log("[bitnet] output.weight must be [%d x %d]\n", m->dim, m->vocab);
            return -1;
        }
        build_lm_head(m, to->data, to->type == GGML_F16);
    } else {
        build_lm_head(m, te->data, te->type == GGML_F16);
    }

    m->inv_freq = kplat_alloc(sizeof(float) * (size_t)m->head_dim / 2);
    for (int i = 0; i < m->head_dim / 2; i++)
        m->inv_freq[i] = (float)k_pow((double)m->theta, -2.0 * i / (double)m->head_dim);
    return 0;
}

void bitnet_alloc_state(bitnet_t *m)
{
    int D = m->dim, F = m->ffn;
    size_t kv = (size_t)m->n_layers * m->n_ctx * m->kv_dim;
    m->x = kplat_alloc(sizeof(float) * D);
    m->xb = kplat_alloc(sizeof(float) * D);
    m->xb2 = kplat_alloc(sizeof(float) * D);
    m->q = kplat_alloc(sizeof(float) * D);
    m->att = kplat_alloc(sizeof(float) * D);
    m->hb = kplat_alloc(sizeof(float) * F);
    m->hb2 = kplat_alloc(sizeof(float) * F);
    m->logits = kplat_alloc(sizeof(float) * m->vocab);
    m->scores = kplat_alloc(sizeof(float) * (size_t)m->n_heads * (m->n_ctx + 16));
    m->rope_cs = kplat_alloc(sizeof(float) * m->head_dim);
    m->aq = kplat_alloc((size_t)(D > F ? D : F) + 64);
    /* KV rows are written at their position before attention reads them
     * (t <= pos), so the cache needs no zero-fill: saves memset-ing up to
     * hundreds of MiB on every /clear */
    m->kcache = kplat_alloc_raw(sizeof(float) * kv);
    m->vcache = kplat_alloc_raw(sizeof(float) * kv);
    m->pos = 0;
}

/* --------------------------------------------------------------- forward */
typedef struct {
    float *out;
    const bitlinear_t *w;
    const int8_t *aq;
    float s;
    int32_t asum;
} bl_job_t;

static void bitlinear_rows(void *ctx, int64_t r0, int64_t r1)
{
    const bl_job_t *j = ctx;
    const int64_t stride = j->w->cols / 4, cols = j->w->cols;
    int32_t (*dot)(const uint8_t *, const int8_t *, int64_t) = g_ops.i2s_dot;
    void (*dot4)(const uint8_t *, int64_t, const int8_t *, int64_t, int32_t *) = g_ops.i2s_dot4;
    const uint8_t *row = j->w->w + r0 * stride;
    int64_t r = r0;
    if (dot4) {
        int32_t d[4];
        for (; r + 4 <= r1; r += 4, row += 4 * stride) {
            dot4(row, stride, j->aq, cols, d);
            for (int k = 0; k < 4; k++)
                j->out[r + k] = (float)(d[k] - j->asum) * j->s;
        }
    }
    for (; r < r1; r++, row += stride)
        j->out[r] = (float)(dot(row, j->aq, cols) - j->asum) * j->s;
}

/* rows are split across all cores once the matrix is big enough to amortize
 * the fork/join (~a few us); tiny matrices stay on the calling core */
static void par_rows(int64_t rows, int64_t cols, kplat_par_fn fn, void *ctx)
{
    int nc = kplat_ncpus();
    if (nc > 1 && rows * cols >= (1 << 20)) {
        int64_t chunk = rows / (nc * 8);
        kplat_parallel_for(rows, chunk < 8 ? 8 : chunk, fn, ctx);
    } else {
        fn(ctx, 0, rows);
    }
}

static void bitlinear(bitnet_t *m, float *out, const bitlinear_t *w, float ascale, int32_t asum)
{
    bl_job_t j = { out, w, m->aq, ascale * w->scale, asum };
    par_rows(w->rows, w->cols, bitlinear_rows, &j);
    m->matvec_calls++;
}

typedef struct {
    bitnet_t *m;
    float as;
} lm_job_t;

static void lm_rows(void *ctx, int64_t r0, int64_t r1)
{
    const lm_job_t *j = ctx;
    const bitnet_t *m = j->m;
    const int64_t D = m->dim;
    int32_t (*dot)(const int8_t *, const int8_t *, int64_t) = g_ops.i8_dot;
    void (*dot4)(const int8_t *, int64_t, const int8_t *, int64_t, int32_t *) = g_ops.i8_dot4;
    int64_t r = r0;
    if (dot4) {
        int32_t d[4];
        for (; r + 4 <= r1; r += 4) {
            dot4(m->lm_q + r * D, D, m->aq, D, d);
            for (int k = 0; k < 4; k++)
                m->logits[r + k] = (float)d[k] * m->lm_scale[r + k] * j->as;
        }
    }
    for (; r < r1; r++)
        m->logits[r] = (float)dot(m->lm_q + r * D, m->aq, D) * m->lm_scale[r] * j->as;
}

/* causal GQA attention for heads [h0, h1): each head has its own score row,
 * so heads can run on different cores with bit-identical results */
typedef struct {
    bitnet_t *m;
    const float *kc, *vc;   /* this layer's cache */
    int pos;
    float scale;
} attn_job_t;

/* parallelize once heads * context * head_dim MACs amortize the fork/join.
 * Measured under KVM on a 2C/4T i5-3210M: below ~2^18 MACs the IPI wake-up and
 * the spinning HT siblings cost more than they save (the tiny 4-head model
 * peaks at 2^17 and is fastest single-core; the 2B model crosses at pos ~100).
 * Override with -DATTN_PAR_MIN=... to re-tune. */
#ifndef ATTN_PAR_MIN
#define ATTN_PAR_MIN (1 << 18)
#endif

static void attn_heads(void *ctx, int64_t h0, int64_t h1)
{
    const attn_job_t *j = ctx;
    const bitnet_t *m = j->m;
    const int HD = m->head_dim, KVD = m->kv_dim, pos = j->pos;
    const int rep = m->n_heads / m->n_kv_heads;
    float (*dot)(const float *, const float *, int64_t) = g_ops.dot;
    void (*axpy)(float *, const float *, float, int64_t) = g_ops.axpy;
    for (int64_t h = h0; h < h1; h++) {
        const float *qh = m->q + h * HD;
        const size_t koff = (size_t)(h / rep) * HD;
        float *sc = m->scores + (size_t)h * (m->n_ctx + 16);
        const float *kp = j->kc + koff;
        for (int t = 0; t <= pos; t++, kp += KVD)
            sc[t] = dot(qh, kp, HD) * j->scale;
        op_softmax(sc, pos + 1);
        float *oh = m->att + h * HD;
        memset(oh, 0, sizeof(float) * HD);
        const float *vp = j->vc + koff;
        for (int t = 0; t <= pos; t++, vp += KVD)
            axpy(oh, vp, sc[t], HD);
    }
}

float *bitnet_forward(bitnet_t *m, int token, int want_logits)
{
    uint64_t t0 = kplat_cycles();
    const int D = m->dim, HD = m->head_dim, KVD = m->kv_dim, pos = m->pos;
    const float att_scale = 1.0f / k_sqrtf((float)HD);
    float *x = m->x;
    int32_t asum;
    float as;

    if (pos >= m->n_ctx)    /* KV cache full: callers must reset (would overflow) */
        return 0;
    if (token < 0 || token >= m->vocab)
        token = 0;
    emb_row(m, token, x);

    /* RoPE table for this position. bitnet-b1.58 uses the NEOX layout (dim i
     * pairs with i + HD/2, as in llama.cpp), so the table is [cos... | sin...] */
    for (int i = 0; i < HD / 2; i++) {
        double s, c;
        k_sincos((double)pos * (double)m->inv_freq[i], &s, &c);
        m->rope_cs[i] = (float)c;
        m->rope_cs[HD / 2 + i] = (float)s;
    }

    for (int l = 0; l < m->n_layers; l++) {
        const bn_layer_t *L = &m->L[l];
        float *kc = m->kcache + ((size_t)l * m->n_ctx) * KVD;
        float *vc = m->vcache + ((size_t)l * m->n_ctx) * KVD;

        /* ---- attention ---- */
        op_rmsnorm(m->xb, x, L->attn_norm, D, m->eps);
        as = op_quant_act(m->aq, m->xb, D, &asum);
        bitlinear(m, m->q, &L->wq, as, asum);
        bitlinear(m, kc + (size_t)pos * KVD, &L->wk, as, asum);
        bitlinear(m, vc + (size_t)pos * KVD, &L->wv, as, asum);
        for (int h = 0; h < m->n_heads; h++)
            g_ops.rope(m->q + h * HD, m->rope_cs, HD);
        for (int h = 0; h < m->n_kv_heads; h++)
            g_ops.rope(kc + (size_t)pos * KVD + h * HD, m->rope_cs, HD);

        attn_job_t aj = { m, kc, vc, pos, att_scale };
        if (kplat_ncpus() > 1 && m->n_heads > 1 &&
            (int64_t)m->n_heads * (pos + 1) * HD >= ATTN_PAR_MIN)
            kplat_parallel_for(m->n_heads, 1, attn_heads, &aj);
        else
            attn_heads(&aj, 0, m->n_heads);
        op_rmsnorm(m->xb2, m->att, L->attn_sub_norm, D, m->eps);
        as = op_quant_act(m->aq, m->xb2, D, &asum);
        bitlinear(m, m->xb, &L->wo, as, asum);
        for (int i = 0; i < D; i++)
            x[i] += m->xb[i];

        /* ---- feed-forward (squared-ReLU GLU) ---- */
        op_rmsnorm(m->xb, x, L->ffn_norm, D, m->eps);
        as = op_quant_act(m->aq, m->xb, D, &asum);
        bitlinear(m, m->hb, &L->gate, as, asum);
        bitlinear(m, m->hb2, &L->up, as, asum);
        g_ops.relu2_mul(m->hb, m->hb2, m->ffn);
        op_rmsnorm(m->hb, m->hb, L->ffn_sub_norm, m->ffn, m->eps);
        as = op_quant_act(m->aq, m->hb, m->ffn, &asum);
        bitlinear(m, m->xb, &L->down, as, asum);
        for (int i = 0; i < D; i++)
            x[i] += m->xb[i];
    }
    m->pos++;

    float *ret = 0;
    if (want_logits) {
        op_rmsnorm(m->xb, x, m->out_norm, D, m->eps);
        as = op_quant_act(m->aq, m->xb, D, &asum);
        if (m->lm_q) {
            lm_job_t j = { m, as };
            par_rows(m->vocab, D, lm_rows, &j);
        } else {
            bitlinear(m, m->logits, &m->out_i2s, as, asum);
        }
        ret = m->logits;
    }
    m->fwd_cycles += kplat_cycles() - t0;
    m->fwd_tokens++;
    return ret;
}

/* -------------------------------------------------------------- sampling */
int bitnet_sample(bitnet_t *m, sampler_t *s, const int32_t *recent, int n_recent)
{
    float *lg = m->logits;
    const int V = m->vocab;
    if (s->rep_penalty > 1.0f && recent) {
        /* penalize each distinct token in the window once (as llama.cpp does);
         * applying it per occurrence compounds to rep^n on common tokens like
         * "the" or "." and pushes the model off fluent text */
        int start = n_recent > s->rep_window ? n_recent - s->rep_window : 0;
        for (int i = start; i < n_recent; i++) {
            int t = recent[i], seen = 0;
            if (t < 0 || t >= V)
                continue;
            for (int j = start; j < i && !seen; j++)
                seen = recent[j] == t;
            if (!seen)
                lg[t] = lg[t] > 0 ? lg[t] / s->rep_penalty : lg[t] * s->rep_penalty;
        }
    }
    /* never sample unused/control tokens other than end-of-turn/eos */
    for (int i = 0; i < V; i++)
        if (m->tok.special[i] && i != m->tok.eos && i != m->tok.eot)
            lg[i] = -1e30f;

    if (s->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; i++)
            if (lg[i] > lg[best])
                best = i;
        return best;
    }
    enum { KMAX = 128 };
    int k = s->top_k > 0 && s->top_k < KMAX ? s->top_k : KMAX;
    int idx[KMAX];
    float val[KMAX];
    int n = 0;
    for (int i = 0; i < V; i++) {
        float v = lg[i];
        if (n < k) {
            int j = n++;
            while (j > 0 && val[j - 1] < v) {
                val[j] = val[j - 1];
                idx[j] = idx[j - 1];
                j--;
            }
            val[j] = v;
            idx[j] = i;
        } else if (v > val[k - 1]) {
            int j = k - 1;
            while (j > 0 && val[j - 1] < v) {
                val[j] = val[j - 1];
                idx[j] = idx[j - 1];
                j--;
            }
            val[j] = v;
            idx[j] = i;
        }
    }
    float mx = val[0], sum = 0;
    for (int i = 0; i < n; i++) {
        val[i] = k_expf((val[i] - mx) / s->temperature);
        sum += val[i];
    }
    /* top-p truncation */
    float cum = 0;
    int cut = n;
    for (int i = 0; i < n; i++) {
        cum += val[i] / sum;
        if (cum >= s->top_p) {
            cut = i + 1;
            break;
        }
    }
    float tot = 0;
    for (int i = 0; i < cut; i++)
        tot += val[i];
    float r = k_rand_f32(&s->rng) * tot;
    for (int i = 0; i < cut; i++) {
        r -= val[i];
        if (r <= 0)
            return idx[i];
    }
    return idx[cut - 1];
}

void bitnet_print_info(const bitnet_t *m)
{
    uint64_t tern = 0;
    for (int l = 0; l < m->n_layers; l++) {
        const bn_layer_t *L = &m->L[l];
        tern += (uint64_t)L->wq.rows * L->wq.cols + (uint64_t)L->wk.rows * L->wk.cols +
                (uint64_t)L->wv.rows * L->wv.cols + (uint64_t)L->wo.rows * L->wo.cols +
                (uint64_t)L->gate.rows * L->gate.cols + (uint64_t)L->up.rows * L->up.cols +
                (uint64_t)L->down.rows * L->down.cols;
    }
    kplat_log("  model    %s (%s)\n", m->name, m->arch);
    kplat_log("  shape    dim=%d ffn=%d layers=%d heads=%d/%d head_dim=%d vocab=%d\n", m->dim,
              m->ffn, m->n_layers, m->n_heads, m->n_kv_heads, m->head_dim, m->vocab);
    kplat_log("  ternary  %lu.%02lu M weights (I2_S, 2 bits each)  ctx=%d/%d  rope=%.0f\n",
              tern / 1000000, (tern / 10000) % 100, m->n_ctx, m->n_ctx_train, (double)m->theta);
}
