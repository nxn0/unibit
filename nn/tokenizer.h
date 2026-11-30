/* nn/tokenizer.h - byte-level BPE (GPT-2 / LLaMA-3 style) from GGUF metadata */
#ifndef UNIBIT_TOKENIZER_H
#define UNIBIT_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"

typedef struct {
    uint64_t key;       /* (a << 32) | b, 0 = empty */
    int32_t rank;
    int32_t id;
} tok_merge_t;

typedef struct {
    uint32_t n_vocab;
    const char **str;           /* raw (unicode-mapped) token strings */
    uint32_t *str_len;
    const uint8_t **bytes;      /* decoded bytes */
    uint32_t *bytes_len;
    uint8_t *special;           /* control / user-defined tokens */
    int32_t *vocab_hash;        /* open addressing: id+1, 0 = empty */
    uint32_t vocab_hash_mask;
    tok_merge_t *merges;
    uint32_t merge_mask;
    uint32_t n_merges;
    int32_t byte_tok[256];
    int32_t bos, eos, eot;      /* -1 if absent */
} tokenizer_t;

int  tok_load(tokenizer_t *t, const gguf_t *g);                 /* 0 = ok */
int  tok_encode(const tokenizer_t *t, const char *text, size_t len, int32_t *out, int max);
int  tok_find(const tokenizer_t *t, const char *s, uint32_t len); /* raw token string */
const uint8_t *tok_piece(const tokenizer_t *t, int id, uint32_t *len);

/* pre-tokenizer: returns end of the chunk starting at i (exposed for tests) */
size_t tok_pretok_next(const uint8_t *d, size_t n, size_t i);

#endif
