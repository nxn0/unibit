/* nn/tokenizer.c - byte-level BPE tokenizer
 *
 * Vocabulary + merges come from GGUF (tokenizer.ggml.tokens / .merges /
 * .token_type).  Token strings use the GPT-2 bytes->unicode mapping.
 * The pre-tokenizer implements the LLaMA-3 split regex
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
 *    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * with ASCII character classes (bytes >= 0x80 count as letters).
 * scripts/bpe.py:pretok() is a byte-exact Python port of this function.
 */
#include "tokenizer.h"
#include "kplat.h"

/* -------------------------------------------------------------- GPT-2 map */
static uint16_t g_b2u[256];     /* byte -> code point */
static int16_t g_u2b[512];      /* code point -> byte (-1 = none) */

static void init_byte_map(void)
{
    int n = 0;
    for (int i = 0; i < 512; i++)
        g_u2b[i] = -1;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        g_b2u[b] = (uint16_t)(printable ? b : 256 + n++);
        g_u2b[g_b2u[b]] = (int16_t)b;
    }
}

static int utf8_put(uint8_t *o, uint32_t cp)
{
    if (cp < 0x80) {
        o[0] = (uint8_t)cp;
        return 1;
    }
    if (cp < 0x800) {
        o[0] = (uint8_t)(0xC0 | (cp >> 6));
        o[1] = (uint8_t)(0x80 | (cp & 0x3F));
        return 2;
    }
    o[0] = (uint8_t)(0xE0 | (cp >> 12));
    o[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    o[2] = (uint8_t)(0x80 | (cp & 0x3F));
    return 3;
}

/* ------------------------------------------------------------------ hashes */
static uint64_t fnv1a(const char *s, uint32_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t mix64(uint64_t x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

int tok_find(const tokenizer_t *t, const char *s, uint32_t len)
{
    uint32_t h = (uint32_t)fnv1a(s, len) & t->vocab_hash_mask;
    for (;;) {
        int32_t v = t->vocab_hash[h];
        if (!v)
            return -1;
        int id = v - 1;
        if (t->str_len[id] == len && !memcmp(t->str[id], s, len))
            return id;
        h = (h + 1) & t->vocab_hash_mask;
    }
}

static const tok_merge_t *merge_find(const tokenizer_t *t, int32_t a, int32_t b)
{
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    key += 1;   /* keep 0 as empty marker */
    uint32_t h = (uint32_t)mix64(key) & t->merge_mask;
    for (;;) {
        const tok_merge_t *m = &t->merges[h];
        if (!m->key)
            return 0;
        if (m->key == key)
            return m;
        h = (h + 1) & t->merge_mask;
    }
}

static uint32_t pow2_at_least(uint64_t n)
{
    uint32_t p = 1;
    while (p < n)
        p <<= 1;
    return p;
}

/* -------------------------------------------------------------------- load */
int tok_load(tokenizer_t *t, const gguf_t *g)
{
    memset(t, 0, sizeof(*t));
    init_byte_map();
    uint32_t ml = 0;
    const char *model = gguf_str(g, "tokenizer.ggml.model", &ml);
    if (!model || ml != 4 || memcmp(model, "gpt2", 4) != 0) {
        kplat_log("[tok] unsupported tokenizer model (need byte-level BPE 'gpt2')\n");
        return -1;
    }
    const gguf_kv_t *tk = gguf_kv(g, "tokenizer.ggml.tokens");
    const gguf_kv_t *mk = gguf_kv(g, "tokenizer.ggml.merges");
    const gguf_kv_t *tt = gguf_kv(g, "tokenizer.ggml.token_type");
    if (!tk || tk->type != GGUF_T_ARR || tk->arr_type != GGUF_T_STR || !mk ||
        mk->type != GGUF_T_ARR || mk->arr_type != GGUF_T_STR || !tk->arr_n ||
        tk->arr_n > 0x10000000u || mk->arr_n > 0x10000000u) {
        kplat_log("[tok] missing tokens/merges\n");
        return -2;
    }
    uint32_t n = (uint32_t)tk->arr_n;
    t->n_vocab = n;
    t->str = kplat_alloc(sizeof(char *) * n);
    t->str_len = kplat_alloc(sizeof(uint32_t) * n);
    t->bytes = kplat_alloc(sizeof(uint8_t *) * n);
    t->bytes_len = kplat_alloc(sizeof(uint32_t) * n);
    t->special = kplat_alloc(n);
    uint32_t hsz = pow2_at_least((uint64_t)n * 2);
    t->vocab_hash = kplat_alloc(sizeof(int32_t) * hsz);
    t->vocab_hash_mask = hsz - 1;

    const uint8_t *p = tk->arr;
    uint64_t total = 0;
    for (uint32_t i = 0; i < n; i++) {
        p = gguf_next_str(p, &t->str[i], &t->str_len[i]);
        total += t->str_len[i];
    }
    if (tt && tt->type == GGUF_T_ARR && tt->arr_n == n && tt->arr_type == GGUF_T_I32) {
        for (uint32_t i = 0; i < n; i++) {
            int32_t ty;
            memcpy(&ty, tt->arr + 4 * i, 4);
            t->special[i] = (ty == 3 || ty == 4 || ty == 5);   /* control/user/unused */
        }
    }
    /* decode every token into raw bytes */
    uint8_t *arena = kplat_alloc(total + 16);
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *s = (const uint8_t *)t->str[i];
        uint32_t len = t->str_len[i], k = 0, o = 0;
        t->bytes[i] = arena;
        if (t->special[i]) {
            memcpy(arena, s, len);
            o = len;
        } else {
            while (k < len) {
                uint32_t cp, c = s[k];
                int extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
                cp = extra == 3 ? c & 7 : extra == 2 ? c & 15 : extra == 1 ? c & 31 : c;
                uint32_t start = k++;
                for (int e = 0; e < extra && k < len; e++)
                    cp = (cp << 6) | (s[k++] & 0x3F);
                if (cp < 512 && g_u2b[cp] >= 0) {
                    arena[o++] = (uint8_t)g_u2b[cp];
                } else {
                    for (uint32_t z = start; z < k; z++)
                        arena[o++] = s[z];
                }
            }
        }
        t->bytes_len[i] = o;
        arena += o;
        /* vocab hash */
        uint32_t h = (uint32_t)fnv1a(t->str[i], t->str_len[i]) & t->vocab_hash_mask;
        while (t->vocab_hash[h])
            h = (h + 1) & t->vocab_hash_mask;
        t->vocab_hash[h] = (int32_t)i + 1;
    }
    /* single-byte tokens */
    for (int b = 0; b < 256; b++) {
        uint8_t u[4];
        int l = utf8_put(u, g_b2u[b]);
        t->byte_tok[b] = tok_find(t, (const char *)u, (uint32_t)l);
        if (t->byte_tok[b] < 0) {
            kplat_log("[tok] vocab lacks byte token %d\n", b);
            return -3;
        }
    }
    /* merges: "A B" -> rank */
    uint32_t nm = (uint32_t)mk->arr_n;
    uint32_t msz = pow2_at_least((uint64_t)nm * 2 + 2);
    t->merges = kplat_alloc(sizeof(tok_merge_t) * msz);
    t->merge_mask = msz - 1;
    t->n_merges = nm;
    char buf[512];
    p = mk->arr;
    for (uint32_t r = 0; r < nm; r++) {
        const char *s;
        uint32_t len;
        p = gguf_next_str(p, &s, &len);
        uint32_t sp = 0;
        while (sp < len && s[sp] != ' ')
            sp++;
        if (sp == len || len - 1 > sizeof(buf))
            continue;
        int a = tok_find(t, s, sp);
        int b = tok_find(t, s + sp + 1, len - sp - 1);
        memcpy(buf, s, sp);
        memcpy(buf + sp, s + sp + 1, len - sp - 1);
        int m = tok_find(t, buf, len - 1);
        if (a < 0 || b < 0 || m < 0)
            continue;
        uint64_t key = (((uint64_t)(uint32_t)a << 32) | (uint32_t)b) + 1;
        uint32_t h = (uint32_t)mix64(key) & t->merge_mask;
        while (t->merges[h].key && t->merges[h].key != key)
            h = (h + 1) & t->merge_mask;
        if (!t->merges[h].key) {
            t->merges[h].key = key;
            t->merges[h].rank = (int32_t)r;
            t->merges[h].id = m;
        }
    }
    t->bos = (int32_t)gguf_u64(g, "tokenizer.ggml.bos_token_id", (uint64_t)-1);
    t->eos = (int32_t)gguf_u64(g, "tokenizer.ggml.eos_token_id", (uint64_t)-1);
    t->eot = tok_find(t, "<|eot_id|>", 10);
    if (t->eot < 0)
        t->eot = (int32_t)gguf_u64(g, "tokenizer.ggml.eot_token_id", (uint64_t)t->eos);
    return 0;
}

/* ------------------------------------------------------------ pretokenizer */
enum { C_L, C_N, C_S, C_P };

static int ccls(uint8_t b)
{
    if ((b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b >= 0x80)
        return C_L;
    if (b >= '0' && b <= '9')
        return C_N;
    if (b == ' ' || (b >= 9 && b <= 13))
        return C_S;
    return C_P;
}

static uint8_t lower(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }

size_t tok_pretok_next(const uint8_t *d, size_t n, size_t i)
{
    uint8_t c = d[i];
    /* 1. contractions */
    if (c == '\'' && i + 1 < n) {
        uint8_t r0 = lower(d[i + 1]), r1 = i + 2 < n ? lower(d[i + 2]) : 0;
        if ((r0 == 'r' && r1 == 'e') || (r0 == 'v' && r1 == 'e') || (r0 == 'l' && r1 == 'l'))
            return i + 3;
        if (r0 == 's' || r0 == 't' || r0 == 'm' || r0 == 'd')
            return i + 2;
    }
    /* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
    size_t j = i;
    int cl = ccls(c);
    if (cl != C_L && cl != C_N && c != '\n' && c != '\r')
        j++;
    if (j < n && ccls(d[j]) == C_L) {
        while (j < n && ccls(d[j]) == C_L)
            j++;
        return j;
    }
    /* 3. \p{N}{1,3} */
    if (cl == C_N) {
        j = i;
        while (j < n && j - i < 3 && ccls(d[j]) == C_N)
            j++;
        return j;
    }
    /* 4.  ?[^\s\p{L}\p{N}]+[\r\n]* */
    j = i;
    if (c == ' ')
        j++;
    if (j < n && ccls(d[j]) == C_P) {
        while (j < n && ccls(d[j]) == C_P)
            j++;
        while (j < n && (d[j] == '\n' || d[j] == '\r'))
            j++;
        return j;
    }
    /* whitespace run */
    j = i;
    while (j < n && ccls(d[j]) == C_S)
        j++;
    if (j == i)
        return i + 1;   /* unreachable for well-formed classes; never stall */
    /* 5. \s*[\r\n]+ */
    size_t last_nl = (size_t)-1;
    for (size_t k = i; k < j; k++)
        if (d[k] == '\n' || d[k] == '\r')
            last_nl = k;
    if (last_nl != (size_t)-1)
        return last_nl + 1;
    /* 6/7. \s+(?!\S) | \s+ */
    if (j < n && j - i > 1)
        j--;
    return j;
}

/* ------------------------------------------------------------------ encode */
static int bpe_chunk(const tokenizer_t *t, const uint8_t *s, size_t len, int32_t *out, int max)
{
    int32_t ids[256];
    int n = 0;
    for (size_t i = 0; i < len && n < 256; i++)
        ids[n++] = t->byte_tok[s[i]];
    while (n > 1) {
        int best = -1;
        int32_t best_rank = 0x7FFFFFFF, best_id = 0;
        for (int k = 0; k + 1 < n; k++) {
            const tok_merge_t *m = merge_find(t, ids[k], ids[k + 1]);
            if (m && m->rank < best_rank) {
                best_rank = m->rank;
                best = k;
                best_id = m->id;
            }
        }
        if (best < 0)
            break;
        ids[best] = best_id;
        for (int k = best + 1; k + 1 < n; k++)
            ids[k] = ids[k + 1];
        n--;
    }
    int w = 0;
    for (int k = 0; k < n && w < max; k++)
        out[w++] = ids[k];
    return w;
}

int tok_encode(const tokenizer_t *t, const char *text, size_t len, int32_t *out, int max)
{
    const uint8_t *d = (const uint8_t *)text;
    size_t i = 0;
    int w = 0;
    while (i < len && w < max) {
        size_t j = tok_pretok_next(d, len, i);
        /* very long chunks are split into 256-byte BPE windows */
        for (size_t s = i; s < j && w < max; s += 256) {
            size_t e = s + 256 < j ? s + 256 : j;
            w += bpe_chunk(t, d + s, e - s, out + w, max - w);
        }
        i = j;
    }
    return w;
}

const uint8_t *tok_piece(const tokenizer_t *t, int id, uint32_t *len)
{
    if (id < 0 || (uint32_t)id >= t->n_vocab) {
        *len = 0;
        return (const uint8_t *)"";
    }
    *len = t->bytes_len[id];
    return t->bytes[id];
}
