/* nn/gguf.c - zero-copy GGUF reader: metadata and tensors point straight into
 * the embedded blob / multiboot module */
#include "gguf.h"
#include "kplat.h"

typedef struct {
    const uint8_t *p, *end;
    int err;
} rd_t;

static uint64_t rd_u64(rd_t *r)
{
    if (r->p + 8 > r->end) {
        r->err = 1;
        return 0;
    }
    uint64_t v;
    memcpy(&v, r->p, 8);
    r->p += 8;
    return v;
}

static uint32_t rd_u32(rd_t *r)
{
    if (r->p + 4 > r->end) {
        r->err = 1;
        return 0;
    }
    uint32_t v;
    memcpy(&v, r->p, 4);
    r->p += 4;
    return v;
}

static void rd_skip(rd_t *r, uint64_t n)
{
    if ((uint64_t)(r->end - r->p) < n) {
        r->err = 1;
        r->p = r->end;
        return;
    }
    r->p += n;
}

static const uint32_t k_scalar_size[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };

/* depth: nested arrays recurse, and each level costs only 12 bytes of file,
 * so a malformed GGUF could otherwise exhaust the kernel stack */
static void rd_skip_value(rd_t *r, uint32_t type, int depth)
{
    if (type == GGUF_T_STR) {
        uint64_t n = rd_u64(r);
        rd_skip(r, n);
    } else if (type == GGUF_T_ARR) {
        uint32_t et = rd_u32(r);
        uint64_t n = rd_u64(r);
        if (depth >= 4) {
            r->err = 1;
        } else if (et == GGUF_T_STR || et == GGUF_T_ARR) {
            for (uint64_t i = 0; i < n && !r->err; i++)
                rd_skip_value(r, et, depth + 1);
        } else if (et < 13 && k_scalar_size[et]) {
            /* n * size can wrap: compare against what is left instead */
            if (n > (uint64_t)(r->end - r->p) / k_scalar_size[et])
                r->err = 1;
            else
                rd_skip(r, n * k_scalar_size[et]);
        } else {
            r->err = 1;
        }
    } else if (type < 13 && k_scalar_size[type]) {
        rd_skip(r, k_scalar_size[type]);
    } else {
        r->err = 1;
    }
}

int gguf_open(gguf_t *g, const uint8_t *data, size_t size)
{
    memset(g, 0, sizeof(*g));
    rd_t r = { data, data + size, 0 };
    if (size < 24 || memcmp(data, "GGUF", 4) != 0)
        return -1;
    r.p += 4;
    g->base = data;
    g->size = size;
    g->version = rd_u32(&r);
    if (g->version < 2 || g->version > 3)
        return -2;
    g->n_tensors = rd_u64(&r);
    g->n_kv = rd_u64(&r);
    if (g->n_kv > 100000 || g->n_tensors > 100000)
        return -3;
    g->kv = kplat_alloc(sizeof(gguf_kv_t) * (g->n_kv + 1));
    g->tensors = kplat_alloc(sizeof(gguf_tensor_t) * (g->n_tensors + 1));
    g->alignment = 32;

    for (uint64_t i = 0; i < g->n_kv && !r.err; i++) {
        gguf_kv_t *kv = &g->kv[i];
        uint64_t kl = rd_u64(&r);
        kv->key = (const char *)r.p;
        kv->key_len = (uint32_t)kl;
        rd_skip(&r, kl);
        kv->type = rd_u32(&r);
        kv->val = r.p;
        if (kv->type == GGUF_T_ARR) {
            const uint8_t *save = r.p;
            kv->arr_type = rd_u32(&r);
            kv->arr_n = rd_u64(&r);
            kv->arr = r.p;
            r.p = save;
        }
        rd_skip_value(&r, kv->type, 0);
    }
    if (r.err)
        return -4;
    g->alignment = (uint32_t)gguf_u64(g, "general.alignment", 32);
    if (!g->alignment)
        g->alignment = 32;

    /* tensor offsets are parked in t->data until the data section start is
     * known (no scratch allocation: the bump allocator never frees) */
    for (uint64_t i = 0; i < g->n_tensors && !r.err; i++) {
        gguf_tensor_t *t = &g->tensors[i];
        uint64_t nl = rd_u64(&r);
        t->name = (const char *)r.p;
        t->name_len = (uint32_t)nl;
        rd_skip(&r, nl);
        t->n_dims = rd_u32(&r);
        if (t->n_dims > 4)
            return -5;
        for (uint32_t d = 0; d < 4; d++)
            t->ne[d] = d < t->n_dims ? rd_u64(&r) : 1;
        t->type = rd_u32(&r);
        t->data = (const uint8_t *)(uintptr_t)rd_u64(&r);
    }
    if (r.err)
        return -6;
    uint64_t hdr = (uint64_t)(r.p - data);
    uint64_t data_off = (hdr + g->alignment - 1) / g->alignment * g->alignment;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        uint64_t off = (uint64_t)(uintptr_t)g->tensors[i].data;
        if (data_off > size || off > size - data_off)
            return -7;
        g->tensors[i].data = data + data_off + off;
    }
    return 0;
}

int gguf_tensor_fits(const gguf_t *g, const gguf_tensor_t *t, uint64_t nbytes)
{
    uint64_t start = (uint64_t)(t->data - g->base);
    return start <= g->size && nbytes <= g->size - start;
}

static int key_eq(const char *k, uint32_t kl, const char *s)
{
    uint32_t i = 0;
    for (; i < kl; i++)
        if (s[i] != k[i] || !s[i])
            return 0;
    return s[i] == 0;
}

const gguf_kv_t *gguf_kv(const gguf_t *g, const char *key)
{
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (key_eq(g->kv[i].key, g->kv[i].key_len, key))
            return &g->kv[i];
    return 0;
}

uint64_t gguf_u64(const gguf_t *g, const char *key, uint64_t def)
{
    const gguf_kv_t *kv = gguf_kv(g, key);
    if (!kv)
        return def;
    const uint8_t *v = kv->val;
    switch (kv->type) {
    case GGUF_T_U8: return v[0];
    case GGUF_T_I8: return (uint64_t)(int64_t)(int8_t)v[0];
    case GGUF_T_U16: { uint16_t x; memcpy(&x, v, 2); return x; }
    case GGUF_T_I16: { int16_t x; memcpy(&x, v, 2); return (uint64_t)(int64_t)x; }
    case GGUF_T_U32: { uint32_t x; memcpy(&x, v, 4); return x; }
    case GGUF_T_I32: { int32_t x; memcpy(&x, v, 4); return (uint64_t)(int64_t)x; }
    case GGUF_T_U64: case GGUF_T_I64: { uint64_t x; memcpy(&x, v, 8); return x; }
    case GGUF_T_BOOL: return v[0];
    default: return def;
    }
}

float gguf_f32(const gguf_t *g, const char *key, float def)
{
    const gguf_kv_t *kv = gguf_kv(g, key);
    if (!kv)
        return def;
    if (kv->type == GGUF_T_F32) {
        float f;
        memcpy(&f, kv->val, 4);
        return f;
    }
    if (kv->type == GGUF_T_F64) {
        double d;
        memcpy(&d, kv->val, 8);
        return (float)d;
    }
    return (float)gguf_u64(g, key, (uint64_t)def);
}

const char *gguf_str(const gguf_t *g, const char *key, uint32_t *len)
{
    const gguf_kv_t *kv = gguf_kv(g, key);
    if (!kv || kv->type != GGUF_T_STR)
        return 0;
    uint64_t n;
    memcpy(&n, kv->val, 8);
    if (len)
        *len = (uint32_t)n;
    return (const char *)kv->val + 8;
}

const gguf_tensor_t *gguf_tensor(const gguf_t *g, const char *name)
{
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (key_eq(g->tensors[i].name, g->tensors[i].name_len, name))
            return &g->tensors[i];
    return 0;
}

const uint8_t *gguf_next_str(const uint8_t *p, const char **s, uint32_t *len)
{
    uint64_t n;
    memcpy(&n, p, 8);
    *s = (const char *)p + 8;
    *len = (uint32_t)n;
    return p + 8 + n;
}
