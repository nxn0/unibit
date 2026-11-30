/* nn/bitnet.h - BitNet b1.58 inference engine (llama.cpp arch "bitnet-b1.58") */
#ifndef UNIBIT_BITNET_H
#define UNIBIT_BITNET_H

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"
#include "tokenizer.h"

typedef struct {
    const uint8_t *w;       /* I2_S packed, rows * cols / 4 bytes */
    float scale;            /* per-tensor absmean scale */
    int rows, cols;
} bitlinear_t;

typedef struct {
    const float *attn_norm, *attn_sub_norm, *ffn_norm, *ffn_sub_norm;
    bitlinear_t wq, wk, wv, wo, gate, up, down;
} bn_layer_t;

typedef struct {
    /* hyper-parameters */
    int dim, ffn, n_layers, n_heads, n_kv_heads, head_dim, kv_dim, vocab;
    int n_ctx_train, n_ctx;
    float eps, theta;
    char arch[32], name[64];

    /* weights (zero-copy into the GGUF blob where possible) */
    gguf_t gguf;
    tokenizer_t tok;
    const uint16_t *emb_f16;
    const float *emb_f32;
    const float *out_norm;
    bitlinear_t out_i2s;    /* used when output.weight is I2_S */
    int8_t *lm_q;           /* int8 output head [vocab][dim] */
    float *lm_scale;        /* per-row dequant scale */
    bn_layer_t *L;
    float *inv_freq;        /* RoPE */

    /* runtime state (re-allocatable for /clear) */
    float *x, *xb, *xb2, *q, *att, *hb, *hb2, *logits, *rope_cs;
    float *scores;          /* [n_heads][n_ctx + 16] attention rows */
    int8_t *aq;
    float *kcache, *vcache; /* [layer][n_ctx][kv_dim] */
    int pos;

    /* telemetry */
    uint64_t fwd_cycles, fwd_tokens, matvec_calls;
} bitnet_t;

typedef struct {
    float temperature;      /* <= 0: greedy */
    int top_k;
    float top_p;
    float rep_penalty;
    int rep_window;
    uint64_t rng;
} sampler_t;

/* parse + bind weights (zero-copy), build int8 LM head; 0 = ok.
 * Call bitnet_alloc_state() afterwards (and again after a bump rewind). */
int  bitnet_load(bitnet_t *m, const uint8_t *blob, size_t size, int n_ctx);
void bitnet_alloc_state(bitnet_t *m);   /* allocate KV cache + scratch, pos = 0 */
/* run one token at position m->pos (then pos++). logits only if want_logits.
 * Returns 0 without doing anything once pos == n_ctx (KV cache full). */
float *bitnet_forward(bitnet_t *m, int token, int want_logits);
int  bitnet_sample(bitnet_t *m, sampler_t *s, const int32_t *recent, int n_recent);
void bitnet_print_info(const bitnet_t *m);

#endif
