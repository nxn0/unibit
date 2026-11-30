/* unikraft_app/main.c - UniBit BitNet b1.58 chat as a Unikraft application.
 *
 * Same engine as the freestanding kernel (../nn, ../arch/x86_64/simd.S), same
 * trained TinyStories GGUF (embedded via model_blob.S).  Unikraft supplies
 * boot, paging, FPU/AVX state, console (COM1 + VGA) and the allocator;
 * this file implements nn/kplat.h on top of it and runs the chat loop.
 * Input is merged from the ukconsole (serial) and a polled PS/2 keyboard.
 */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <uk/console.h>
#include <uk/pm.h>
#include <uk/plat/time.h>

#include "nn/bitnet.h"
#include "nn/kplat.h"
#include "nn/ops.h"
#include "drivers/keyboard.h"

extern const uint8_t model_blob_start[], model_blob_end[];

/* ------------------------------------------------------------- kplat */
static uint64_t g_arena_size;
static uint8_t *g_arena;
static uint64_t g_arena_off;

static void *arena_alloc(size_t size, int zero)
{
    size = (size + 63) & ~(size_t)63;
    if (g_arena_off + size > g_arena_size) {
        kplat_log("\n[unibit] FATAL: arena exhausted (%lu bytes requested)\n", (unsigned long)size);
        uk_pm_syscrash();
    }
    void *p = g_arena + g_arena_off;
    g_arena_off += size;
    if (zero)
        memset(p, 0, size);
    return p;
}

void *kplat_alloc(size_t size) { return arena_alloc(size, 1); }
void *kplat_alloc_raw(size_t size) { return arena_alloc(size, 0); }

static void out_c(char c, void *ctx)
{
    (void)ctx;
    putchar(c);
}

void kplat_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    k_vformat(out_c, 0, fmt, ap);
    va_end(ap);
    fflush(stdout);
}

uint64_t kplat_cycles(void) { return (uint64_t)ukplat_monotonic_clock(); }
double kplat_seconds(uint64_t ns) { return (double)ns / 1e9; }

/* the Unikraft build runs on one core (cooperative scheduler) */
void kplat_parallel_for(int64_t n, int64_t chunk, kplat_par_fn fn, void *ctx)
{
    (void)chunk;
    fn(ctx, 0, n);
}

int kplat_ncpus(void) { return 1; }

/* ------------------------------------------------------------- CPU */
static void cpuid(uint32_t l, uint32_t s, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d)
{
    __asm__ volatile("cpuid" : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d) : "a"(l), "c"(s));
}

static void detect_simd(void)
{
    uint32_t a, b, c, d, max;
    cpuid(0, 0, &max, &b, &c, &d);
    cpuid(1, 0, &a, &b, &c, &d);
    int sse2 = (d >> 26) & 1, ssse3 = (c >> 9) & 1, osxsave = (c >> 27) & 1;
    int avx = (c >> 28) & 1, avx2 = 0, hv = (c >> 31) & 1;
    if (max >= 7) {
        uint32_t a7, b7, c7, d7;
        cpuid(7, 0, &a7, &b7, &c7, &d7);
        avx2 = (b7 >> 5) & 1;
    }
    int os_avx = 0;
    if (osxsave) {
        uint32_t lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        os_avx = (lo & 6) == 6;
    }
    if (!os_avx)
        avx = avx2 = 0;
    ops_init(sse2, ssse3, avx, avx2);
    if (hv) {
        char sig[13];
        cpuid(0x40000000u, 0, &a, &b, &c, &d);
        memcpy(sig, &b, 4);
        memcpy(sig + 4, &c, 4);
        memcpy(sig + 8, &d, 4);
        sig[12] = 0;
        if (!strcmp(sig, "TCGTCGTCGTCG"))
            ops_set_tcg(1);   /* QEMU without KVM: emulator-tuned int8 kernels */
    }
}

/* ------------------------------------------------------------- input */
static int g_last_cr;

/* type-ahead: keys typed during generation are drained by interrupted();
 * keep them for the next readline() instead of dropping them */
#define TYPEAHEAD 256
static unsigned char g_ta[TYPEAHEAD];
static unsigned g_ta_head, g_ta_tail;

static int getc_raw(void)
{
    char ch;
    if (uk_console_in(&ch, 1) == 1) {
        int c = (unsigned char)ch;
        if (c == '\r') {
            g_last_cr = 1;
            return '\n';
        }
        if (c == '\n' && g_last_cr) {
            g_last_cr = 0;
            return -1;
        }
        g_last_cr = 0;
        return c == 0x7F ? '\b' : c;
    }
    return kbd_getc();
}

static int getc_nb(void)
{
    if (g_ta_head != g_ta_tail)
        return g_ta[g_ta_tail++ % TYPEAHEAD];
    return getc_raw();
}

static int readline(char *buf, int max)
{
    int n = 0;
    for (;;) {
        int c = getc_nb();
        if (c < 0) {
            __asm__ volatile("pause");
            continue;
        }
        if (c == '\n') {
            putchar('\n');
            fflush(stdout);
            buf[n] = 0;
            return n;
        }
        if (c == 0x03) {
            kplat_log("^C\n");
            buf[0] = 0;
            return 0;
        }
        if (c == '\b') {
            if (n > 0) {
                n--;
                kplat_log("\b \b");
                fflush(stdout);
            }
            continue;
        }
        if (c < 0x20 || n >= max - 1)
            continue;
        buf[n++] = (char)c;
        putchar(c);
        fflush(stdout);
    }
}

static int interrupted(void)
{
    int c;
    while ((c = getc_raw()) >= 0) {
        if (c == 0x03) {
            g_ta_head = g_ta_tail = 0;  /* Ctrl-C discards what was typed ahead */
            return 1;
        }
        if (g_ta_head - g_ta_tail < TYPEAHEAD)
            g_ta[g_ta_head++ % TYPEAHEAD] = (unsigned char)c;
    }
    return 0;
}

/* ------------------------------------------------------------- chat */
static bitnet_t g_m;
static sampler_t g_s;
static uint64_t g_state_mark;
static int32_t *g_hist;
static int g_nhist, g_pending = -1, g_max_new = 200;

static void reset_context(void)
{
    g_arena_off = g_state_mark;     /* rewind: KV cache + scratch re-created */
    bitnet_alloc_state(&g_m);
    g_hist = kplat_alloc(sizeof(int32_t) * (size_t)(g_m.n_ctx + 8));
    g_nhist = 0;
    g_pending = -1;
}

static void feed(int tok, int want)
{
    bitnet_forward(&g_m, tok, want);
    if (g_nhist < g_m.n_ctx)
        g_hist[g_nhist++] = tok;
}

static void turn(const char *line)
{
    static int32_t prompt[2048];
    int n = 0;
    if (g_m.pos == 0 && g_pending < 0)
        prompt[n++] = g_m.tok.bos >= 0 ? g_m.tok.bos : g_m.tok.eos;
    if (g_pending >= 0)
        prompt[n++] = g_pending;
    n += tok_encode(&g_m.tok, line, strlen(line), prompt + n, 2048 - n);
    if (g_m.pos + n + 16 >= g_m.n_ctx) {
        kplat_log("  (context full - starting a fresh story)\n");
        reset_context();
        turn(line);
        return;
    }
    g_pending = -1;
    uint64_t t0 = kplat_cycles();
    for (int i = 0; i < n; i++)
        feed(prompt[i], i == n - 1);
    uint64_t t1 = kplat_cycles();

    kplat_log("* %s", line);
    fflush(stdout);
    int gen = 0, stop = 0, intr = 0;
    while (gen < g_max_new && g_m.pos + 2 < g_m.n_ctx) {
        int tok = bitnet_sample(&g_m, &g_s, g_hist, g_nhist);
        if (tok == g_m.tok.eos || tok == g_m.tok.eot) {
            g_pending = tok;
            stop = 1;
            break;
        }
        uint32_t len;
        const uint8_t *pc = tok_piece(&g_m.tok, tok, &len);
        for (uint32_t i = 0; i < len; i++)
            putchar(pc[i] < 0x80 ? pc[i] : '?');   /* vgacons is plain ASCII */
        fflush(stdout);
        gen++;
        feed(tok, 1);
        if (interrupted()) {
            intr = 1;
            break;
        }
    }
    double tg = kplat_seconds(kplat_cycles() - t1), tp = kplat_seconds(t1 - t0);
    kplat_log("\n  -- %d tok | %.2f tok/s | prefill %d tok %.2f s | ctx %d/%d%s\n", gen,
           tg > 0 ? gen / tg : 0.0, n, tp, g_m.pos, g_m.n_ctx,
           intr ? " | interrupted" : stop ? "" : " | max tokens");
}

int main(int argc, char *argv[])
{
    (void)argc;
    (void)argv;
    /* one arena for the engine: largest block the buddy allocator gives us */
    for (g_arena_size = 64ull << 20; g_arena_size >= (16ull << 20); g_arena_size >>= 1)
        if ((g_arena = memalign(4096, g_arena_size)))
            break;
    if (!g_arena) {
        kplat_log("[unibit] cannot allocate a 16 MiB arena (give QEMU more RAM)\n");
        return 1;
    }
    detect_simd();
    kbd_init();
    kplat_log("\n=================================================================\n");
    kplat_log("  UniBit on Unikraft - BitNet b1.58 ternary LLM (nolibc, KVM plat)\n");
    kplat_log("=================================================================\n");
    if (ops_selftest())
        kplat_log("  WARNING: SIMD self-test mismatch\n");
    kplat_log("  kernels  %s   arena %lu MiB\n", g_ops.name, (unsigned long)(g_arena_size >> 20));

    uint64_t t0 = kplat_cycles();
    if (bitnet_load(&g_m, model_blob_start, (size_t)(model_blob_end - model_blob_start), 512)) {
        kplat_log("[unibit] model load failed\n");
        return 1;
    }
    g_state_mark = g_arena_off;
    reset_context();
    kplat_log("  loaded in %.2f s\n", kplat_seconds(kplat_cycles() - t0));
    bitnet_print_info(&g_m);
    g_s = (sampler_t){ 0.8f, 40, 0.9f, 1.1f, 64, kplat_cycles() };
    kplat_log("\n  Story completion: type the start of a story and press Enter.\n"
           "  Commands: /clear /stats /temp <f> /seed <n> /halt   (Ctrl-C stops)\n");

    static char line[1024];
    for (;;) {
        kplat_log("\n> ");
        fflush(stdout);
        int n = readline(line, sizeof(line));
        while (n > 0 && line[n - 1] == ' ')
            line[--n] = 0;
        if (n <= 0)
            continue;
        if (!strcmp(line, "/halt") || !strcmp(line, "/exit")) {
            kplat_log("  halting.\n");
            uk_pm_syshalt();
        } else if (!strcmp(line, "/clear")) {
            reset_context();
            kplat_log("  context cleared (arena %lu KiB in use)\n", (unsigned long)(g_arena_off >> 10));
        } else if (!strcmp(line, "/stats")) {
            bitnet_print_info(&g_m);
            kplat_log("  forward  %lu passes, %.2f ms avg | arena %lu KiB | kernels %s\n",
                   (unsigned long)g_m.fwd_tokens,
                   g_m.fwd_tokens ? kplat_seconds(g_m.fwd_cycles) * 1000.0 / g_m.fwd_tokens : 0.0,
                   (unsigned long)(g_arena_off >> 10), g_ops.name);
        } else if (!strncmp(line, "/temp ", 6)) {
            g_s.temperature = k_strtof(line + 6);
        } else if (!strncmp(line, "/seed ", 6)) {
            g_s.rng = (uint64_t)k_atol(line + 6);
        } else if (line[0] == '/') {
            kplat_log("  unknown command\n");
        } else {
            turn(line);
        }
    }
}
