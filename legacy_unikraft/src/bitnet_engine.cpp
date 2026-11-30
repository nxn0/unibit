#include "bitnet_engine.hpp"
#include "bitnet_asm.h"
#include "bitnet_math.h"

#include <stddef.h>
#include <stdint.h>

extern "C" {
void *malloc(size_t size);
void *calloc(size_t nmemb, size_t size);
void free(void *ptr);
void *memset(void *s, int c, size_t n);
void *memcpy(void *dest, const void *src, size_t n);
int printf(const char *fmt, ...);
int putchar(int c);

extern const uint8_t bitnet_model_blob_start[];
extern const uint8_t bitnet_model_blob_end[];
}

/* Freestanding C++ allocator hooks */
void *operator new(size_t size) { return malloc(size); }
void *operator new[](size_t size) { return malloc(size); }
void operator delete(void *ptr) noexcept { free(ptr); }
void operator delete(void *ptr, size_t) noexcept { free(ptr); }
void operator delete[](void *ptr) noexcept { free(ptr); }
void operator delete[](void *ptr, size_t) noexcept { free(ptr); }

namespace {

int32_t i2s_dot_scalar(const uint8_t *packed_w, const int8_t *act_q8, int32_t n)
{
    int32_t sum = 0;
    const int32_t nb = n / 128;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t *pw = packed_w + b * 32;
        const int8_t *pa = act_q8 + b * 128;
        for (int32_t j = 0; j < 32; ++j) {
            const uint8_t byte = pw[j];
            sum += (int32_t)((byte >> 6) & 3u) * (int32_t)pa[j + 0];
            sum += (int32_t)((byte >> 4) & 3u) * (int32_t)pa[j + 32];
            sum += (int32_t)((byte >> 2) & 3u) * (int32_t)pa[j + 64];
            sum += (int32_t)(byte & 3u) * (int32_t)pa[j + 96];
        }
    }
    return sum;
}

bool read_bitlinear(const uint8_t *&ptr, const uint8_t *end,
                    uint32_t rows, uint32_t cols, BitLinearView &out)
{
    if (cols == 0 || (cols % 128u) != 0) {
        return false;
    }
    const size_t qbytes = (size_t)rows * (size_t)(cols / 4u);
    if ((size_t)(end - ptr) < qbytes + sizeof(float)) {
        return false;
    }
    out.rows = rows;
    out.cols = cols;
    out.qweights = ptr;
    ptr += qbytes;
    memcpy(&out.scale, ptr, sizeof(float));
    ptr += sizeof(float);
    return true;
}

bool read_floats(const uint8_t *&ptr, const uint8_t *end,
                 size_t count, const float *&out)
{
    const size_t nbytes = count * sizeof(float);
    if ((size_t)(end - ptr) < nbytes) {
        return false;
    }
    out = reinterpret_cast<const float *>(ptr);
    ptr += nbytes;
    return true;
}

} /* namespace */

bool BitNetModel::init(const uint8_t *blob, size_t blob_size)
{
    destroy();
    if (!blob || blob_size < sizeof(BitNetHeader)) {
        return false;
    }

    memcpy(&hdr_, blob, sizeof(BitNetHeader));
    if (hdr_.magic != UNIBIT_MAGIC || hdr_.version != UNIBIT_VERSION) {
        return false;
    }
    if (hdr_.dim == 0 || (hdr_.dim % 128u) != 0 ||
        hdr_.ffn_dim == 0 || (hdr_.ffn_dim % 128u) != 0 ||
        hdr_.n_layers == 0 || hdr_.n_heads == 0 || hdr_.n_kv_heads == 0 ||
        (hdr_.dim % hdr_.n_heads) != 0 || (hdr_.n_heads % hdr_.n_kv_heads) != 0 ||
        hdr_.vocab_size == 0 || hdr_.max_seq_len == 0) {
        return false;
    }

    const uint8_t *ptr = blob + sizeof(BitNetHeader);
    const uint8_t *end = blob + blob_size;

    const uint32_t head_dim = hdr_.dim / hdr_.n_heads;
    const uint32_t kv_dim = hdr_.n_kv_heads * head_dim;
    const uint32_t qkv_out_dim = (hdr_.n_heads + 2u * hdr_.n_kv_heads) * head_dim;

    if (!read_floats(ptr, end, (size_t)hdr_.vocab_size * hdr_.dim, tok_embeddings_)) {
        return false;
    }

    layers_ = static_cast<LayerWeights *>(calloc(hdr_.n_layers, sizeof(LayerWeights)));
    if (!layers_) {
        destroy();
        return false;
    }

    for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
        LayerWeights &lw = layers_[l];
        if (!read_floats(ptr, end, hdr_.dim, lw.attn_norm) ||
            !read_bitlinear(ptr, end, qkv_out_dim, hdr_.dim, lw.wqkv) ||
            !read_floats(ptr, end, hdr_.dim, lw.attn_sub_norm) ||
            !read_bitlinear(ptr, end, hdr_.dim, hdr_.dim, lw.wo) ||
            !read_floats(ptr, end, hdr_.dim, lw.ffn_norm) ||
            !read_bitlinear(ptr, end, 2u * hdr_.ffn_dim, hdr_.dim, lw.w13) ||
            !read_floats(ptr, end, hdr_.ffn_dim, lw.ffn_sub_norm) ||
            !read_bitlinear(ptr, end, hdr_.dim, hdr_.ffn_dim, lw.w2)) {
            destroy();
            return false;
        }
    }

    if (!read_floats(ptr, end, hdr_.dim, final_norm_) ||
        !read_bitlinear(ptr, end, hdr_.vocab_size, hdr_.dim, lm_head_)) {
        destroy();
        return false;
    }

    const uint32_t max_act_cols = (hdr_.ffn_dim > hdr_.dim) ? hdr_.ffn_dim : hdr_.dim;
    x_        = static_cast<float *>(malloc(hdr_.dim * sizeof(float)));
    xb_       = static_cast<float *>(malloc(hdr_.dim * sizeof(float)));
    xb2_      = static_cast<float *>(malloc(hdr_.dim * sizeof(float)));
    qkv_      = static_cast<float *>(malloc(qkv_out_dim * sizeof(float)));
    attn_out_ = static_cast<float *>(malloc(hdr_.dim * sizeof(float)));
    ffn_buf_  = static_cast<float *>(malloc(2u * hdr_.ffn_dim * sizeof(float)));
    scores_   = static_cast<float *>(malloc(hdr_.max_seq_len * sizeof(float)));
    logits_   = static_cast<float *>(malloc(hdr_.vocab_size * sizeof(float)));
    act_q8_   = static_cast<int8_t *>(malloc(max_act_cols * sizeof(int8_t)));
    k_cache_  = static_cast<float *>(calloc((size_t)hdr_.n_layers * hdr_.max_seq_len * kv_dim, sizeof(float)));
    v_cache_  = static_cast<float *>(calloc((size_t)hdr_.n_layers * hdr_.max_seq_len * kv_dim, sizeof(float)));

    if (!x_ || !xb_ || !xb2_ || !qkv_ || !attn_out_ || !ffn_buf_ ||
        !scores_ || !logits_ || !act_q8_ || !k_cache_ || !v_cache_) {
        destroy();
        return false;
    }

    has_ssse3_ = (bitnet_cpu_has_ssse3() != 0);
    matmul_calls_ = 0;
    initialized_ = true;
    return true;
}

void BitNetModel::destroy()
{
    free(layers_);
    free(x_);
    free(xb_);
    free(xb2_);
    free(qkv_);
    free(attn_out_);
    free(ffn_buf_);
    free(scores_);
    free(logits_);
    free(act_q8_);
    free(k_cache_);
    free(v_cache_);

    layers_ = nullptr;
    x_ = xb_ = xb2_ = qkv_ = attn_out_ = ffn_buf_ = scores_ = logits_ = nullptr;
    act_q8_ = nullptr;
    k_cache_ = v_cache_ = nullptr;
    initialized_ = false;
}

void BitNetModel::reset_cache()
{
    if (!initialized_) {
        return;
    }
    const uint32_t head_dim = hdr_.dim / hdr_.n_heads;
    const uint32_t kv_dim = hdr_.n_kv_heads * head_dim;
    const size_t cache_bytes = (size_t)hdr_.n_layers * hdr_.max_seq_len * kv_dim * sizeof(float);
    memset(k_cache_, 0, cache_bytes);
    memset(v_cache_, 0, cache_bytes);
    matmul_calls_ = 0;
}

void BitNetModel::rms_norm(float *out, const float *x, const float *weight, uint32_t n) const
{
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    const float inv_rms = 1.0f / bn_sqrtf(ss / (float)n + hdr_.norm_eps);
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void BitNetModel::bit_linear(float *out, const float *x, const BitLinearView &w)
{
    /* Per-token dynamic int8 absmax quantization (BitLinearKernel.quant_input) */
    float absmax = 1e-5f;
    for (uint32_t i = 0; i < w.cols; ++i) {
        const float ax = bn_fabsf(x[i]);
        if (ax > absmax) {
            absmax = ax;
        }
    }
    const float act_scale = 127.0f / absmax;
    int32_t act_sum = 0;
    for (uint32_t i = 0; i < w.cols; ++i) {
        float q = bn_roundf(x[i] * act_scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -128.0f) q = -128.0f;
        const int8_t qi = static_cast<int8_t>(q);
        act_q8_[i] = qi;
        act_sum += static_cast<int32_t>(qi);
    }

    const size_t row_bytes = w.cols / 4u;
    const float combined_scale = w.scale / act_scale;

    for (uint32_t r = 0; r < w.rows; ++r) {
        const uint8_t *row_ptr = w.qweights + (size_t)r * row_bytes;
        const int32_t raw_dot = has_ssse3_
            ? bitnet_i2s_dot_ssse3(row_ptr, act_q8_, static_cast<int32_t>(w.cols))
            : i2s_dot_scalar(row_ptr, act_q8_, static_cast<int32_t>(w.cols));
        /* Subtract act_sum to shift packed {0, 1, 2} back to ternary {-1, 0, +1} */
        out[r] = static_cast<float>(raw_dot - act_sum) * combined_scale;
    }
    ++matmul_calls_;
}

void BitNetModel::apply_rope(float *vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos) const
{
    for (uint32_t h = 0; h < n_heads; ++h) {
        float *vh = vec + h * head_dim;
        for (uint32_t j = 0; j < head_dim; j += 2) {
            const float freq = 1.0f / bn_powf(hdr_.rope_theta, static_cast<float>(j) / static_cast<float>(head_dim));
            const float angle = static_cast<float>(pos) * freq;
            const float c = bn_cosf(angle);
            const float s = bn_sinf(angle);
            const float v0 = vh[j];
            const float v1 = vh[j + 1];
            vh[j]     = v0 * c - v1 * s;
            vh[j + 1] = v0 * s + v1 * c;
        }
    }
}

int BitNetModel::forward_step(uint32_t token, uint32_t pos)
{
    if (!initialized_ || token >= hdr_.vocab_size || pos >= hdr_.max_seq_len) {
        return -1;
    }

    const uint32_t dim = hdr_.dim;
    const uint32_t head_dim = dim / hdr_.n_heads;
    const uint32_t kv_dim = hdr_.n_kv_heads * head_dim;
    const uint32_t heads_per_group = hdr_.n_heads / hdr_.n_kv_heads;
    const float inv_sqrt_hd = 1.0f / bn_sqrtf(static_cast<float>(head_dim));

    /* Embedding lookup */
    memcpy(x_, tok_embeddings_ + (size_t)token * dim, dim * sizeof(float));

    for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
        const LayerWeights &lw = layers_[l];

        /* 1. Attention block: RMSNorm -> BitLinear wqkv -> RoPE -> GQA -> sub_norm -> BitLinear wo */
        rms_norm(xb_, x_, lw.attn_norm, dim);
        bit_linear(qkv_, xb_, lw.wqkv);

        float *q = qkv_;
        float *k = qkv_ + dim;
        float *v = qkv_ + dim + kv_dim;

        apply_rope(q, hdr_.n_heads, head_dim, pos);
        apply_rope(k, hdr_.n_kv_heads, head_dim, pos);

        const size_t layer_cache_base = (size_t)l * hdr_.max_seq_len * kv_dim;
        memcpy(k_cache_ + layer_cache_base + (size_t)pos * kv_dim, k, kv_dim * sizeof(float));
        memcpy(v_cache_ + layer_cache_base + (size_t)pos * kv_dim, v, kv_dim * sizeof(float));

        for (uint32_t h = 0; h < hdr_.n_heads; ++h) {
            const float *qh = q + h * head_dim;
            const uint32_t kvh = h / heads_per_group;

            float max_score = -1e30f;
            for (uint32_t t = 0; t <= pos; ++t) {
                const float *kt = k_cache_ + layer_cache_base + (size_t)t * kv_dim + kvh * head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    dot += qh[d] * kt[d];
                }
                const float sc = dot * inv_sqrt_hd;
                scores_[t] = sc;
                if (sc > max_score) {
                    max_score = sc;
                }
            }

            float sum_exp = 0.0f;
            for (uint32_t t = 0; t <= pos; ++t) {
                const float w = bn_expf(scores_[t] - max_score);
                scores_[t] = w;
                sum_exp += w;
            }
            const float inv_sum = 1.0f / sum_exp;

            float *ah = attn_out_ + h * head_dim;
            memset(ah, 0, head_dim * sizeof(float));
            for (uint32_t t = 0; t <= pos; ++t) {
                const float w = scores_[t] * inv_sum;
                const float *vt = v_cache_ + layer_cache_base + (size_t)t * kv_dim + kvh * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    ah[d] += w * vt[d];
                }
            }
        }

        rms_norm(xb_, attn_out_, lw.attn_sub_norm, dim);
        bit_linear(xb2_, xb_, lw.wo);
        for (uint32_t i = 0; i < dim; ++i) {
            x_[i] += xb2_[i];
        }

        /* 2. FeedForward block: RMSNorm -> w13 -> ReLU^2 * gate -> ffn_sub_norm -> w2 */
        rms_norm(xb_, x_, lw.ffn_norm, dim);
        bit_linear(ffn_buf_, xb_, lw.w13);

        const float *x1 = ffn_buf_;
        const float *x3 = ffn_buf_ + hdr_.ffn_dim;
        float *inner = ffn_buf_; /* reuse first half safely */
        for (uint32_t i = 0; i < hdr_.ffn_dim; ++i) {
            const float r = (x1[i] > 0.0f) ? x1[i] : 0.0f;
            inner[i] = (r * r) * x3[i];
        }

        rms_norm(inner, inner, lw.ffn_sub_norm, hdr_.ffn_dim);
        bit_linear(xb2_, inner, lw.w2);
        for (uint32_t i = 0; i < dim; ++i) {
            x_[i] += xb2_[i];
        }
    }

    rms_norm(xb_, x_, final_norm_, dim);
    bit_linear(logits_, xb_, lm_head_);

    uint32_t best_tok = 0;
    float best_logit = logits_[0];
    for (uint32_t v = 1; v < hdr_.vocab_size; ++v) {
        if (logits_[v] > best_logit) {
            best_logit = logits_[v];
            best_tok = v;
        }
    }
    return static_cast<int>(best_tok);
}

extern "C" int bitnet_self_test(void)
{
    uint8_t w[64];
    int8_t a[256];
    for (int i = 0; i < 64; ++i) {
        const uint8_t w0 = static_cast<uint8_t>((i * 3 + 0) % 3);
        const uint8_t w1 = static_cast<uint8_t>((i * 3 + 1) % 3);
        const uint8_t w2 = static_cast<uint8_t>((i * 3 + 2) % 3);
        const uint8_t w3 = static_cast<uint8_t>((i * 5 + 1) % 3);
        w[i] = static_cast<uint8_t>((w0 << 6) | (w1 << 4) | (w2 << 2) | w3);
    }
    for (int i = 0; i < 256; ++i) {
        a[i] = static_cast<int8_t>((i % 255) - 127);
    }

    const int32_t ref = i2s_dot_scalar(w, a, 256);
    const int has_ssse3 = bitnet_cpu_has_ssse3();
    const int32_t simd = has_ssse3 ? bitnet_i2s_dot_ssse3(w, a, 256) : ref;
    return (ref == simd) ? 0 : -1;
}

extern "C" int bitnet_run_embedded(const char *prompt, uint32_t max_tokens, BitNetRunStats *stats_out)
{
    const size_t blob_size = static_cast<size_t>(bitnet_model_blob_end - bitnet_model_blob_start);
    BitNetModel model;
    if (!model.init(bitnet_model_blob_start, blob_size)) {
        printf("[bitnet] ERROR: failed to initialize embedded BitNet model (size=%lu)\n",
               (unsigned long)blob_size);
        return -1;
    }

    const BitNetHeader &h = model.header();
    printf("\n[bitnet] Model %luB (.rodata) | dim=%u ffn=%u L=%u H=%u/%u\n",
           (unsigned long)blob_size, h.dim, h.ffn_dim, h.n_layers, h.n_heads, h.n_kv_heads);
    printf("[bitnet] I2_S 2-bit ternary | %s\n",
           model.using_ssse3() ? "x86_64 SSSE3 ASM" : "scalar C++");

    model.reset_cache();
    const uint64_t t0 = bitnet_rdtsc();

    printf("[bitnet] Output: %s", prompt);

    uint32_t pos = 0;
    int next_tok = 0;
    for (const char *p = prompt; *p != '\0' && pos < h.max_seq_len; ++p, ++pos) {
        const uint32_t tok = static_cast<uint8_t>(*p) % h.vocab_size;
        next_tok = model.forward_step(tok, pos);
        if (next_tok < 0) {
            model.destroy();
            return -1;
        }
    }

    uint32_t generated = 0;
    while (generated < max_tokens && pos < h.max_seq_len) {
        if (next_tok == 0 || next_tok == '\n') {
            putchar('\n');
            ++generated;
            break;
        }
        putchar(next_tok);
        ++generated;
        next_tok = model.forward_step(static_cast<uint32_t>(next_tok), pos);
        if (next_tok < 0) {
            break;
        }
        ++pos;
    }
    if (next_tok != '\n' && next_tok != 0) {
        putchar('\n');
    }

    const uint64_t t1 = bitnet_rdtsc();
    if (stats_out) {
        stats_out->tokens_generated = generated;
        stats_out->total_cycles = t1 - t0;
        stats_out->matmul_calls = model.last_matmul_calls();
        stats_out->ssse3_enabled = model.using_ssse3() ? 1 : 0;
    }

    model.destroy();
    return 0;
}
