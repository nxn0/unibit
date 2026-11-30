/* nn/gguf.h - zero-copy GGUF (v2/v3) reader */
#ifndef UNIBIT_GGUF_H
#define UNIBIT_GGUF_H

#include <stddef.h>
#include <stdint.h>

enum {
    GGUF_T_U8 = 0, GGUF_T_I8, GGUF_T_U16, GGUF_T_I16, GGUF_T_U32, GGUF_T_I32,
    GGUF_T_F32, GGUF_T_BOOL, GGUF_T_STR, GGUF_T_ARR, GGUF_T_U64, GGUF_T_I64, GGUF_T_F64,
};

enum { GGML_F32 = 0, GGML_F16 = 1, GGML_I2_S = 36 };

typedef struct {
    const char *key;
    uint32_t key_len;
    uint32_t type;
    const uint8_t *val;     /* scalar value or string record (u64 len + bytes) */
    uint32_t arr_type;      /* for arrays */
    uint64_t arr_n;
    const uint8_t *arr;     /* first array element */
} gguf_kv_t;

typedef struct {
    const char *name;
    uint32_t name_len;
    uint32_t n_dims;
    uint64_t ne[4];
    uint32_t type;
    const uint8_t *data;
} gguf_tensor_t;

typedef struct {
    const uint8_t *base;
    size_t size;
    uint32_t version;
    uint64_t n_kv, n_tensors;
    gguf_kv_t *kv;
    gguf_tensor_t *tensors;
    uint32_t alignment;
} gguf_t;

int  gguf_open(gguf_t *g, const uint8_t *data, size_t size);   /* 0 = ok */
const gguf_kv_t *gguf_kv(const gguf_t *g, const char *key);
uint64_t gguf_u64(const gguf_t *g, const char *key, uint64_t def);
float    gguf_f32(const gguf_t *g, const char *key, float def);
const char *gguf_str(const gguf_t *g, const char *key, uint32_t *len);
const gguf_tensor_t *gguf_tensor(const gguf_t *g, const char *name);
/* 1 if nbytes of tensor data lie inside the blob */
int gguf_tensor_fits(const gguf_t *g, const gguf_tensor_t *t, uint64_t nbytes);
/* iterate a string array: returns pointer to next record, fills s/len */
const uint8_t *gguf_next_str(const uint8_t *p, const char **s, uint32_t *len);

#endif
