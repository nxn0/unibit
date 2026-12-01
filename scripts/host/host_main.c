/* scripts/host/host_main.c - hosted Linux harness for the exact same nn/ engine
 * and arch/x86_64/simd.S kernels that run inside the unikernel.  Used to
 * validate models (incl. the 2B GGUF) at native speed before booting them.
 *
 *   bitnet_host model.gguf [-p prompt] [-n N] [-t temp] [--chat] [--simd L]
 *                          [--threads N] [--tcg 0|1] [--tokenize text] [--selftest]
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include <cpuid.h>

#include "../../nn/bitnet.h"
#include "../../nn/ops.h"
#include "../../nn/kplat.h"

void *kplat_alloc(size_t size)
{
    void *p = aligned_alloc(64, (size + 63) & ~(size_t)63);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    memset(p, 0, size);
    return p;
}

void *kplat_alloc_raw(size_t size)
{
    void *p = aligned_alloc(64, (size + 63) & ~(size_t)63);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

static void out_c(char c, void *ctx)
{
    (void)ctx;
    fputc(c, stdout);
}

void kplat_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    k_vformat(out_c, 0, fmt, ap);
    va_end(ap);
    fflush(stdout);
}

uint64_t kplat_cycles(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

double kplat_seconds(uint64_t c) { return (double)c / 1e9; }

/* same chunked work-sharing scheme as arch/x86_64/smp.c, on a persistent
 * pthread pool (spawning threads per call cost more than small matvecs) */
static int g_threads = 1;
typedef struct {
    kplat_par_fn fn;
    void *ctx;
    int64_t n, chunk;
    int64_t next;
} host_job_t;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv_start = PTHREAD_COND_INITIALIZER, g_cv_done = PTHREAD_COND_INITIALIZER;
static host_job_t *g_job;
static uint64_t g_gen;
static int g_busy, g_pool;

static void run_job(host_job_t *j)
{
    for (;;) {
        int64_t s = __atomic_fetch_add(&j->next, j->chunk, __ATOMIC_RELAXED);
        if (s >= j->n)
            break;
        j->fn(j->ctx, s, s + j->chunk < j->n ? s + j->chunk : j->n);
    }
}

static void *pool_worker(void *arg)
{
    (void)arg;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&g_mu);
        while (g_gen == seen)
            pthread_cond_wait(&g_cv_start, &g_mu);
        seen = g_gen;
        host_job_t *j = g_job;
        pthread_mutex_unlock(&g_mu);
        run_job(j);
        pthread_mutex_lock(&g_mu);
        if (--g_busy == 0)
            pthread_cond_signal(&g_cv_done);
        pthread_mutex_unlock(&g_mu);
    }
    return 0;
}

void kplat_parallel_for(int64_t n, int64_t chunk, kplat_par_fn fn, void *ctx)
{
    host_job_t j = { fn, ctx, n, chunk < 1 ? 1 : chunk, 0 };
    int nt = g_threads - 1;
    if (nt <= 0 || n <= j.chunk) {
        run_job(&j);
        return;
    }
    if (!g_pool) {
        for (int i = 0; i < nt; i++) {
            pthread_t th;
            pthread_create(&th, 0, pool_worker, 0);
            pthread_detach(th);
        }
        g_pool = 1;
    }
    pthread_mutex_lock(&g_mu);
    g_job = &j;
    g_busy = nt;
    g_gen++;
    pthread_cond_broadcast(&g_cv_start);
    pthread_mutex_unlock(&g_mu);
    run_job(&j);
    pthread_mutex_lock(&g_mu);
    while (g_busy)
        pthread_cond_wait(&g_cv_done, &g_mu);
    pthread_mutex_unlock(&g_mu);
}

int kplat_ncpus(void) { return g_threads; }

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [-p prompt] [-n N] [-t temp] [--chat] "
                        "[--simd scalar|sse2|ssse3|avx2] [--threads N] [--tcg 0|1] [--tokenize text] [--selftest]\n", argv[0]);
        return 2;
    }
    const char *prompt = "Once upon a time";
    const char *tokenize = 0;
    int n_gen = 64, ctx = 1024, chat = 0, selftest = 0, simd = -1, tcg = -1;
    float temp = 0.0f;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-p") && i + 1 < argc)
            prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc)
            n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc)
            temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            g_threads = atoi(argv[++i]) < 1 ? 1 : atoi(argv[i]) > 64 ? 64 : atoi(argv[i]);
        else if (!strcmp(argv[i], "--tcg") && i + 1 < argc)
            tcg = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chat"))
            chat = 1;
        else if (!strcmp(argv[i], "--rawchat"))
            chat = 2;    /* prompt is the full transcript; literal <|eot_id|> -> EOT token */
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)
            ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--selftest"))
            selftest = 1;
        else if (!strcmp(argv[i], "--tokenize") && i + 1 < argc)
            tokenize = argv[++i];
        else if (!strcmp(argv[i], "--simd") && i + 1 < argc) {
            const char *s = argv[++i];
            simd = !strcmp(s, "scalar") ? SIMD_SCALAR : !strcmp(s, "sse2") ? SIMD_SSE2
                 : !strcmp(s, "ssse3") ? SIMD_SSSE3 : SIMD_AVX2;
        }
    }
    __builtin_cpu_init();
    ops_init(__builtin_cpu_supports("sse2"), __builtin_cpu_supports("ssse3"),
             __builtin_cpu_supports("avx"), __builtin_cpu_supports("avx2"));
    if (tcg < 0) {     /* auto: QEMU user/system emulation reports "TCGTCGTCGTCG" */
        unsigned a, b, c, d;
        char sig[13] = { 0 };
        tcg = 0;
        if (__get_cpuid(1, &a, &b, &c, &d) && (c >> 31) & 1) {
            __cpuid(0x40000000u, a, b, c, d);
            memcpy(sig, &b, 4);
            memcpy(sig + 4, &c, 4);
            memcpy(sig + 8, &d, 4);
            tcg = !strcmp(sig, "TCGTCGTCGTCG");
        }
    }
    ops_set_tcg(tcg);
    if (selftest && ops_selftest())
        return 1;
    if (simd >= 0 && !ops_set_level((simd_level_t)simd)) {
        fprintf(stderr, "simd level unsupported on this CPU\n");
        return 1;
    }
    printf("[host] kernels: %s\n", g_ops.name);

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 1;
    }
    struct stat st;
    fstat(fd, &st);
    const uint8_t *blob = mmap(0, (size_t)st.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    if (blob == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    static bitnet_t m;
    uint64_t t0 = kplat_cycles();
    if (bitnet_load(&m, blob, (size_t)st.st_size, ctx))
        return 1;
    bitnet_alloc_state(&m);
    printf("[host] loaded in %.2fs\n", kplat_seconds(kplat_cycles() - t0));
    bitnet_print_info(&m);

    static int32_t toks[8192];
    if (tokenize) {
        int n = tok_encode(&m.tok, tokenize, strlen(tokenize), toks, 8192);
        for (int i = 0; i < n; i++)
            printf("%d ", toks[i]);
        printf("\n");
        return 0;
    }

    int n = 0;
    if (chat == 2) {
        if (m.tok.bos >= 0)
            toks[n++] = m.tok.bos;
        const char *p = prompt;
        for (;;) {
            const char *e = strstr(p, "<|eot_id|>");
            size_t l = e ? (size_t)(e - p) : strlen(p);
            n += tok_encode(&m.tok, p, l, toks + n, 8192 - 16 - n);
            if (!e)
                break;
            toks[n++] = m.tok.eot;
            p = e + 10;
        }
    } else if (chat) {
        /* BitNet-b1.58-2B-4T template: "Role: content<|eot_id|>... Assistant: " */
        if (m.tok.bos >= 0)
            toks[n++] = m.tok.bos;
        char buf[4096];
        snprintf(buf, sizeof(buf), "User: %s", prompt);
        n += tok_encode(&m.tok, buf, strlen(buf), toks + n, 8192 - 16 - n);
        toks[n++] = m.tok.eot;
        n += tok_encode(&m.tok, "Assistant: ", 11, toks + n, 8192 - n);
    } else {
        toks[n++] = m.tok.bos >= 0 ? m.tok.bos : m.tok.eos;
        n += tok_encode(&m.tok, prompt, strlen(prompt), toks + n, 8192 - n);
    }
    if (n >= m.n_ctx) {     /* the KV cache holds n_ctx positions */
        fprintf(stderr, "prompt (%d tokens) does not fit the %d-token context\n", n, m.n_ctx);
        return 1;
    }
    printf("[host] prompt tokens (%d):", n);
    for (int i = 0; i < n; i++)
        printf(" %d", toks[i]);
    printf("\n%s", chat ? "" : prompt);
    fflush(stdout);

    sampler_t s = { temp, 40, 0.9f, 1.0f, 64, 42 };
    t0 = kplat_cycles();
    for (int i = 0; i < n - 1; i++)
        bitnet_forward(&m, toks[i], 0);
    bitnet_forward(&m, toks[n - 1], 1);
    uint64_t t1 = kplat_cycles();
    int gen = 0;
    for (; gen < n_gen && m.pos < m.n_ctx; gen++) {
        int nx = bitnet_sample(&m, &s, toks, n);
        if (nx == m.tok.eos || nx == m.tok.eot)
            break;
        uint32_t len;
        const uint8_t *pc = tok_piece(&m.tok, nx, &len);
        fwrite(pc, 1, len, stdout);
        fflush(stdout);
        toks[n++] = nx;
        bitnet_forward(&m, nx, 1);
    }
    uint64_t t2 = kplat_cycles();
    printf("\n[host] prefill %d tok %.2fs | gen %d tok %.2fs = %.2f tok/s\n", n - gen,
           kplat_seconds(t1 - t0), gen, kplat_seconds(t2 - t1),
           gen / (kplat_seconds(t2 - t1) + 1e-9));
    return 0;
}
