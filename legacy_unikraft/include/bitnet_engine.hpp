#ifndef BITNET_ENGINE_HPP
#define BITNET_ENGINE_HPP

#include <stdint.h>
#include <stddef.h>

#define UNIBIT_MAGIC 0x54494255u /* "UBIT" little-endian */
#define UNIBIT_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BitNetHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    float norm_eps;
    float rope_theta;
    uint32_t reserved;
} BitNetHeader;

typedef struct BitNetRunStats {
    uint32_t tokens_generated;
    uint64_t total_cycles;
    uint64_t matmul_calls;
    int ssse3_enabled;
} BitNetRunStats;

int bitnet_self_test(void);
int bitnet_run_embedded(const char *prompt, uint32_t max_tokens, BitNetRunStats *stats_out);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus

struct BitLinearView {
    uint32_t rows;
    uint32_t cols;
    const uint8_t *qweights; /* rows * (cols / 4) bytes in I2_S interleaved layout */
    float scale;             /* FP32 tensor scale */
};

struct LayerWeights {
    const float *attn_norm;
    BitLinearView wqkv;
    const float *attn_sub_norm;
    BitLinearView wo;
    const float *ffn_norm;
    BitLinearView w13;
    const float *ffn_sub_norm;
    BitLinearView w2;
};

class BitNetModel {
public:
    bool init(const uint8_t *blob, size_t blob_size);
    void destroy();
    void reset_cache();

    const BitNetHeader &header() const { return hdr_; }
    uint32_t last_matmul_calls() const { return matmul_calls_; }
    bool using_ssse3() const { return has_ssse3_; }

    /* Run one forward step for token at position `pos`, returning argmax next token. */
    int forward_step(uint32_t token, uint32_t pos);

private:
    BitNetHeader hdr_{};
    const float *tok_embeddings_ = nullptr;
    LayerWeights *layers_ = nullptr;
    const float *final_norm_ = nullptr;
    BitLinearView lm_head_{};

    /* Inference scratch buffers & KV cache */
    float *x_ = nullptr;
    float *xb_ = nullptr;
    float *xb2_ = nullptr;
    float *qkv_ = nullptr;
    float *attn_out_ = nullptr;
    float *ffn_buf_ = nullptr;
    float *scores_ = nullptr;
    float *logits_ = nullptr;
    int8_t *act_q8_ = nullptr;
    float *k_cache_ = nullptr; /* [n_layers, max_seq_len, kv_dim] */
    float *v_cache_ = nullptr;

    uint32_t matmul_calls_ = 0;
    bool has_ssse3_ = false;
    bool initialized_ = false;

    void rms_norm(float *out, const float *x, const float *weight, uint32_t n) const;
    void bit_linear(float *out, const float *x, const BitLinearView &w);
    void apply_rope(float *vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos) const;
};

#endif /* __cplusplus */

#endif /* BITNET_ENGINE_HPP */
