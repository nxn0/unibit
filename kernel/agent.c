/* kernel/agent.c - Claude-Code-style terminal agent loop on bare metal
 *
 *   > user prompt            (line editing: Backspace, Ctrl-U, Ctrl-C)
 *   ⏺ streamed model output  (Ctrl-C interrupts generation)
 *     ⎿ 42 tok · 11.8 tok/s · prefill 12 tok 0.31 s · ctx 97/1024
 *
 * The KV-cache persists across turns; /clear rewinds the bump allocator to
 * the mark taken before the KV-cache was allocated and re-creates it.
 */
#include "agent.h"
#include "lib.h"
#include "mem.h"
#include "console.h"
#include "../drivers/vga.h"
#include "../arch/x86_64/cpu.h"
#include "../nn/bitnet.h"
#include "../nn/ops.h"

#define LINE_MAX_LEN 1024

static bitnet_t g_m;
static sampler_t g_s;
static bump_mark_t g_state_mark;
static int32_t *g_hist;         /* every token in the KV cache, for rep-penalty */
static int g_nhist;
static int g_chat;              /* 1: BitNet chat template, 0: story completion */
static int g_pending = -1;      /* token to feed at the start of the next turn */
static int g_max_new = 256;
static uint64_t g_turns, g_total_gen;
static double g_last_tps;

/* ------------------------------------------------------------------- ui */
static int utf8_width(const char *s)
{
    int w = 0;
    for (; *s; s++)
        if (((uint8_t)*s & 0xC0) != 0x80)
            w++;
    return w;
}

static void box_line(const char *txt, con_color_t col)
{
    const int inner = 62;
    con_set_color(COL_ACCENT);
    con_write("\xe2\x94\x82 ");     /* │ */
    con_set_color(col);
    con_write(txt);
    for (int i = utf8_width(txt); i < inner; i++)
        con_putc(' ');
    con_set_color(COL_ACCENT);
    con_write(" \xe2\x94\x82\n");
}

static void box_edge(int top)
{
    con_set_color(COL_ACCENT);
    con_write(top ? "\xe2\x95\xad" : "\xe2\x95\xb0");   /* ╭ ╰ */
    for (int i = 0; i < 64; i++)
        con_write("\xe2\x94\x80");                         /* ─ */
    con_write(top ? "\xe2\x95\xae\n" : "\xe2\x95\xaf\n");  /* ╮ ╯ */
}

static void update_status(const char *state)
{
    char l[96], r[64];
    k_snprintf(l, sizeof(l), " UniBit \xb3 %s \xb3 %s", g_ops.name, g_m.name);
    k_snprintf(r, sizeof(r), "%s \xb3 ctx %d/%d \xb3 %.1f tok/s ", state, g_m.pos, g_m.n_ctx,
               g_last_tps);
    con_status(l, r);
}

static void banner(void)
{
    char line[128];
    con_putc('\n');
    box_edge(1);
    box_line("\xe2\x9c\xbb Welcome to UniBit", COL_BANNER);
    box_line("", COL_TEXT);
    box_line("  BitNet b1.58 ternary LLM on a freestanding x86_64 unikernel", COL_TEXT);
    box_line("  no OS \xc2\xb7 no libc \xc2\xb7 I2_S {-1,0,+1} weights \xc2\xb7 int8 SIMD", COL_DIM);
    box_line("", COL_TEXT);
    k_snprintf(line, sizeof(line), "  model  %.50s", g_m.name);
    box_line(line, COL_TEXT);
    k_snprintf(line, sizeof(line), "  mode   %s", g_chat ? "chat (User/Assistant template)"
                                                        : "story completion (type a story opening)");
    box_line(line, COL_TEXT);
    k_snprintf(line, sizeof(line), "  simd   %s   ctx %d   mem used %lu MiB", g_ops.name,
               g_m.n_ctx, mem_used() >> 20);
    box_line(line, COL_TEXT);
    box_line("", COL_TEXT);
    box_line("  /help for commands \xc2\xb7 Ctrl-C stops generation", COL_DIM);
    box_edge(0);
    con_set_color(COL_TEXT);
}

static void help(void)
{
    con_set_color(COL_DIM);
    kprintf("  /clear          reset conversation (rewind bump allocator + KV-cache)\n"
            "  /stats          model, memory and throughput statistics\n"
            "  /temp <f>       sampling temperature (0 = greedy)   now %.2f\n"
            "  /topk <n>       top-k                                now %d\n"
            "  /topp <f>       nucleus top-p                        now %.2f\n"
            "  /rep <f>        repetition penalty                   now %.2f\n"
            "  /max <n>        max new tokens per reply             now %d\n"
            "  /simd <lvl>     scalar | sse2 | ssse3 | avx2         now %s\n"
            "  /bench          time one forward pass per SIMD level\n"
            "  /reboot /halt   reset or power off the machine\n",
            (double)g_s.temperature, g_s.top_k, (double)g_s.top_p, (double)g_s.rep_penalty,
            g_max_new, g_ops.name);
    con_set_color(COL_TEXT);
}

/* ----------------------------------------------------------- conversation */
static void reset_context(void)
{
    bump_release(g_state_mark);
    bitnet_alloc_state(&g_m);
    g_hist = bump_alloc(sizeof(int32_t) * (size_t)(g_m.n_ctx + 8), 64);
    g_nhist = 0;
    g_pending = -1;
}

static void feed(int tok, int want_logits)
{
    if (!bitnet_forward(&g_m, tok, want_logits) && g_m.pos >= g_m.n_ctx)
        return;     /* KV cache full: nothing was computed (turn() prevents this) */
    if (g_nhist < g_m.n_ctx)    /* g_hist has n_ctx + 8 slots */
        g_hist[g_nhist++] = tok;
}

static int build_prompt(const char *line, int32_t *out, int max)
{
    int n = 0;
    int len = (int)strlen(line);
    if (g_chat) {
        if (g_m.pos == 0 && g_pending < 0 && g_m.tok.bos >= 0)
            out[n++] = g_m.tok.bos;
        if (g_pending >= 0)
            out[n++] = g_pending;
        n += tok_encode(&g_m.tok, "User: ", 6, out + n, max - n);
        n += tok_encode(&g_m.tok, line, (size_t)len, out + n, max - n);
        if (n < max)
            out[n++] = g_m.tok.eot;
        n += tok_encode(&g_m.tok, "Assistant: ", 11, out + n, max - n);
    } else {
        if (g_m.pos == 0 && g_pending < 0)
            out[n++] = g_m.tok.bos >= 0 ? g_m.tok.bos : g_m.tok.eos;
        if (g_pending >= 0)
            out[n++] = g_pending;
        n += tok_encode(&g_m.tok, line, (size_t)len, out + n, max - n);
    }
    return n;
}

static void turn(const char *line)
{
    static int32_t prompt[LINE_MAX_LEN * 2 + 64];
    int n = build_prompt(line, prompt, (int)ARRAY_SIZE(prompt));
    if (g_m.pos + n + 16 >= g_m.n_ctx) {
        con_set_color(COL_WARN);
        kprintf("  (context full - starting a fresh conversation)\n");
        reset_context();
        n = build_prompt(line, prompt, (int)ARRAY_SIZE(prompt));
        if (n + 16 >= g_m.n_ctx) {
            kprintf("  prompt too long for context window\n");
            con_set_color(COL_TEXT);
            return;
        }
    }
    g_pending = -1;

    /* prefill */
    update_status("prefill");
    uint64_t t0 = rdtsc();
    for (int i = 0; i < n; i++)
        feed(prompt[i], i == n - 1);
    uint64_t t1 = rdtsc();

    /* agent reply */
    con_set_color(COL_AGENT);
    con_write("\xe2\x8f\xba ");     /* ⏺ */
    con_set_color(COL_TEXT);
    if (!g_chat) {
        con_set_color(COL_DIM);
        con_write(line);
        con_set_color(COL_TEXT);
    }
    int gen = 0, stopped = 0, interrupted = 0, ctx_full = 0;
    uint64_t tg0 = rdtsc();
    while (gen < g_max_new) {
        int tok = bitnet_sample(&g_m, &g_s, g_hist, g_nhist);
        if (tok == g_m.tok.eot || tok == g_m.tok.eos) {
            g_pending = tok;    /* closes the turn in the KV cache next time */
            stopped = 1;
            break;
        }
        uint32_t len;
        const uint8_t *pc = tok_piece(&g_m.tok, tok, &len);
        if (g_chat && gen == 0)   /* trim the space the template leaves */
            while (len && (*pc == ' ')) {
                pc++;
                len--;
            }
        con_write_n((const char *)pc, len);
        gen++;
        if (g_m.pos + 2 >= g_m.n_ctx) {
            g_pending = -1;
            ctx_full = 1;
            break;
        }
        feed(tok, 1);
        double dt = tsc_seconds(rdtsc() - tg0);
        g_last_tps = dt > 0 ? gen / dt : 0;
        if ((gen & 3) == 0)
            update_status("generating");
        if (con_interrupt_pending()) {
            interrupted = 1;
            break;
        }
    }
    if (!stopped && g_chat)
        g_pending = g_m.tok.eot;
    double tgen = tsc_seconds(rdtsc() - tg0), tpre = tsc_seconds(t1 - t0);
    g_last_tps = tgen > 0 ? gen / tgen : 0;
    g_turns++;
    g_total_gen += (uint64_t)gen;

    con_putc('\n');
    con_set_color(COL_DIM);
    kprintf("  \xe2\x8e\xbf %d tok \xc2\xb7 %.2f tok/s \xc2\xb7 prefill %d tok %.2f s (%.1f tok/s) "
            "\xc2\xb7 ctx %d/%d%s\n",
            gen, g_last_tps, n, tpre, tpre > 0 ? n / tpre : 0.0, g_m.pos, g_m.n_ctx,
            interrupted ? " \xc2\xb7 interrupted" : ctx_full ? " \xc2\xb7 context full"
                        : stopped ? "" : " \xc2\xb7 max tokens");
    con_set_color(COL_TEXT);
    update_status("idle");
}

static void bench(void)
{
    simd_level_t saved = g_ops.level;
    con_set_color(COL_DIM);
    kprintf("  one forward pass (pos %d) per kernel level:\n", g_m.pos);
    for (int lv = SIMD_SCALAR; lv <= SIMD_AVX2; lv++) {
        if (!ops_set_level((simd_level_t)lv))
            continue;
        int pos = g_m.pos;
        uint64_t t0 = rdtsc();
        bitnet_forward(&g_m, g_m.tok.bos >= 0 ? g_m.tok.bos : 0, 1);
        double dt = tsc_seconds(rdtsc() - t0);
        g_m.pos = pos;     /* discard the benchmark token */
        kprintf("    %-14s %8.2f ms  (%.2f tok/s)\n", g_ops.name, dt * 1000.0, dt > 0 ? 1.0 / dt : 0.0);
    }
    ops_set_level(saved);
    con_set_color(COL_TEXT);
}

static void stats(void)
{
    con_set_color(COL_DIM);
    bitnet_print_info(&g_m);
    kprintf("  tokens   %lu forward passes, %lu generated over %lu turns, %lu matvecs\n",
            g_m.fwd_tokens, g_total_gen, g_turns, g_m.matvec_calls);
    if (g_m.fwd_tokens)
        kprintf("  speed    %.2f ms per forward pass on average\n",
                tsc_seconds(g_m.fwd_cycles) * 1000.0 / (double)g_m.fwd_tokens);
    kprintf("  memory   bump used %lu MiB (%lu KiB) of %lu MiB free RAM\n", mem_used() >> 20,
            mem_used() >> 10, mem_total_free() >> 20);
    kprintf("  sampler  temp %.2f top-k %d top-p %.2f rep %.2f\n", (double)g_s.temperature,
            g_s.top_k, (double)g_s.top_p, (double)g_s.rep_penalty);
    con_set_color(COL_TEXT);
}

static int command(const char *c)
{
    if (!strcmp(c, "/help") || !strcmp(c, "/?")) {
        help();
    } else if (!strcmp(c, "/clear")) {
        reset_context();
        con_set_color(COL_OK);
        kprintf("  context cleared (KV-cache re-allocated, %lu MiB in use)\n", mem_used() >> 20);
        con_set_color(COL_TEXT);
        update_status("idle");
    } else if (!strcmp(c, "/stats")) {
        stats();
    } else if (!strcmp(c, "/bench")) {
        bench();
    } else if (!strncmp(c, "/temp ", 6)) {
        g_s.temperature = k_strtof(c + 6);
    } else if (!strncmp(c, "/topk ", 6)) {
        g_s.top_k = (int)k_atol(c + 6);
    } else if (!strncmp(c, "/topp ", 6)) {
        g_s.top_p = k_strtof(c + 6);
    } else if (!strncmp(c, "/rep ", 5)) {
        g_s.rep_penalty = k_strtof(c + 5);
    } else if (!strncmp(c, "/max ", 5)) {
        long v = k_atol(c + 5);
        g_max_new = v > 0 ? (int)v : g_max_new;
    } else if (!strncmp(c, "/simd ", 6)) {
        const char *s = c + 6;
        simd_level_t l = !strcmp(s, "scalar") ? SIMD_SCALAR : !strcmp(s, "sse2") ? SIMD_SSE2
                       : !strcmp(s, "ssse3") ? SIMD_SSSE3 : SIMD_AVX2;
        if (!ops_set_level(l))
            kprintf("  %s not supported on this CPU\n", s);
        kprintf("  kernels: %s\n", g_ops.name);
    } else if (!strcmp(c, "/halt") || !strcmp(c, "/exit") || !strcmp(c, "/quit")) {
        kprintf("  halting.\n");
        machine_halt(0);
    } else if (!strcmp(c, "/reboot")) {
        vga_flush(1);
        outb(0x64, 0xFE);
        cpu_halt_forever();
    } else {
        return 0;
    }
    return 1;
}

static float opt_f(const char *k, float d)
{
    char b[32];
    return kcmdline_get(k, b, sizeof(b)) ? k_strtof(b) : d;
}

void agent_run(const uint8_t *gguf, size_t size)
{
    char b[32];
    int ctx = kcmdline_get("ctx", b, sizeof(b)) ? (int)k_atol(b) : 1024;
    con_status(" UniBit  loading model...", 0);
    uint64_t t0 = rdtsc();
    if (bitnet_load(&g_m, gguf, size, ctx)) {
        con_set_color(COL_ERR);
        kprintf("  model load failed\n");
        machine_halt(5);
    }
    g_state_mark = bump_mark();
    reset_context();
    con_set_color(COL_TEXT);
    kprintf("  \xe2\x9c\x93 model ready in %.2f s\n", tsc_seconds(rdtsc() - t0));
    con_set_color(COL_DIM);
    bitnet_print_info(&g_m);
    con_set_color(COL_TEXT);

    g_chat = g_m.tok.eot >= 0 && g_m.tok.eot != g_m.tok.eos;
    g_s.temperature = opt_f("temp", g_chat ? 0.6f : 0.8f);
    g_s.top_k = (int)opt_f("topk", 40);
    g_s.top_p = opt_f("topp", 0.9f);
    g_s.rep_penalty = opt_f("rep", g_chat ? 1.05f : 1.1f);
    g_s.rep_window = 64;
    g_s.rng = kcmdline_get("seed", b, sizeof(b)) ? (uint64_t)k_atol(b) : rdtsc();
    g_max_new = (int)opt_f("max", g_chat ? 256 : 200);

    banner();
    update_status("idle");

    static char line[LINE_MAX_LEN];
    for (;;) {
        con_putc('\n');
        con_set_color(COL_ACCENT);
        con_write("> ");
        con_set_color(COL_USER);
        int n = con_readline(line, sizeof(line));
        con_set_color(COL_TEXT);
        if (n <= 0)
            continue;
        /* trim */
        while (n > 0 && line[n - 1] == ' ')
            line[--n] = 0;
        char *p = line;
        while (*p == ' ')
            p++;
        if (!*p)
            continue;
        if (*p == '/') {
            if (!command(p)) {
                con_set_color(COL_WARN);
                kprintf("  unknown command %s (try /help)\n", p);
                con_set_color(COL_TEXT);
            }
            continue;
        }
        turn(p);
    }
}
