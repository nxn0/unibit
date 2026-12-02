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
#include "../net/stack.h"
#include "../net/netapi.h"
#include "../net/web.h"
#include "../net/http.h"
#include "../net/tls.h"
#include "../net/crypto.h"
#include "../net/calc.h"
#include "../drivers/usb.h"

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
static int g_web;               /* the model may call the web search tool */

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
    if (g_net.up) {
        char ip[16];
        ip_to_str(g_net.ip, ip);
        k_snprintf(line, sizeof(line), "  net    %s %s \xc2\xb7 web tool %s", g_net.dhcp ? "DHCP" : "static",
                   ip, g_web ? "on (model can search)" : "off");
    } else {
        k_snprintf(line, sizeof(line), "  net    %s", g_net.nic ? "NIC found, no address" : "no NIC");
    }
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
            "  /web on|off     let the model search the web         now %s\n"
            "  /search <q>     web search (DuckDuckGo, Wikipedia fallback)\n"
            "  /fetch <url>    download a page and show its text (http/https)\n"
            "  /net  /ping <host>   network status, ICMP echo\n"
            "  /dhcp  /usb     redo link + DHCP (cable/phone added), USB devices\n"
            "  /reboot /halt   reset or power off the machine\n",
            (double)g_s.temperature, g_s.top_k, (double)g_s.top_p, (double)g_s.rep_penalty,
            g_max_new, g_ops.name, g_web ? "on" : "off");
    con_set_color(COL_TEXT);
}

/* ----------------------------------------------------------- conversation */
static int g_sys_pos = -1;      /* KV-cache length holding the system prompt */
static int g_sys_nhist;
static char g_webtext[64 * 1024];

static void reset_context(void)
{
    bump_release(g_state_mark);
    bitnet_alloc_state(&g_m);
    g_hist = bump_alloc(sizeof(int32_t) * (size_t)(g_m.n_ctx + 8), 64);
    g_nhist = 0;
    g_pending = -1;
    g_sys_pos = -1;
}

/* drop the conversation but keep the (expensive to prefill) system prompt:
 * its keys/values stay valid in the cache, we just rewind the position */
static void rewind_context(void)
{
    if (g_sys_pos > 0) {
        g_m.pos = g_sys_pos;
        g_nhist = g_sys_nhist;
        g_pending = -1;
    } else {
        reset_context();
    }
}

static void feed(int tok, int want_logits)
{
    if (!bitnet_forward(&g_m, tok, want_logits) && g_m.pos >= g_m.n_ctx)
        return;     /* KV cache full: nothing was computed (turn() prevents this) */
    if (g_nhist < g_m.n_ctx)    /* g_hist has n_ctx + 8 slots */
        g_hist[g_nhist++] = tok;
}

/* tokenize text in which the literal "<|eot_id|>" stands for the EOT token */
static int encode_marked(const char *s, int32_t *out, int max)
{
    int n = 0;
    for (;;) {
        const char *e = strstr(s, "<|eot_id|>");
        size_t l = e ? (size_t)(e - s) : strlen(s);
        n += tok_encode(&g_m.tok, s, l, out + n, max - n);
        if (!e || n >= max)
            break;
        out[n++] = g_m.tok.eot;
        s = e + 10;
    }
    return n;
}

/* one template turn: [pending EOT] "Role: text" EOT "Assistant: " */
static int build_turn(const char *role, const char *text, int32_t *out, int max)
{
    int n = 0;
    int len = (int)strlen(text);
    if (g_chat) {
        if (g_m.pos == 0 && g_pending < 0 && g_m.tok.bos >= 0)
            out[n++] = g_m.tok.bos;
        if (g_pending >= 0)
            out[n++] = g_pending;
        n += tok_encode(&g_m.tok, role, strlen(role), out + n, max - n);
        n += tok_encode(&g_m.tok, ": ", 2, out + n, max - n);
        n += tok_encode(&g_m.tok, text, (size_t)len, out + n, max - n);
        if (n < max)
            out[n++] = g_m.tok.eot;
        n += tok_encode(&g_m.tok, "Assistant: ", 11, out + n, max - n);
    } else {
        if (g_m.pos == 0 && g_pending < 0)
            out[n++] = g_m.tok.bos >= 0 ? g_m.tok.bos : g_m.tok.eos;
        if (g_pending >= 0)
            out[n++] = g_pending;
        n += tok_encode(&g_m.tok, text, (size_t)len, out + n, max - n);
    }
    return n;
}

/* returns 0 (with the segment rolled back out of the KV cache) on Ctrl-C */
static int prefill(const int32_t *t, int n, const char *what)
{
    char st[48];
    int pos0 = g_m.pos, nhist0 = g_nhist;
    for (int i = 0; i < n; i++) {
        if ((i & 7) == 7 && con_interrupt_pending()) {
            g_m.pos = pos0;
            g_nhist = nhist0;
            return 0;
        }
        feed(t[i], i == n - 1);
        if (n > 24 && (i & 15) == 15) {
            k_snprintf(st, sizeof(st), "%s %d/%d", what, i + 1, n);
            update_status(st);
        }
    }
    return 1;
}

/* ---------------------------------------------------------- system prompt */
static void rtc_date(char *out, size_t cap)
{
    uint8_t v[4];
    static const uint8_t regs[4] = { 7, 8, 9, 0x32 };   /* day, month, year, century */
    for (int tries = 0; tries < 1000; tries++) {
        outb(0x70, 0x0A);
        if (!(inb(0x71) & 0x80))     /* no update in progress */
            break;
    }
    for (int i = 0; i < 4; i++) {
        outb(0x70, regs[i]);
        v[i] = inb(0x71);
    }
    outb(0x70, 0x0B);
    int bcd = !(inb(0x71) & 4);
    for (int i = 0; i < 4 && bcd; i++)
        v[i] = (uint8_t)((v[i] >> 4) * 10 + (v[i] & 15));
    int year = (v[3] >= 19 && v[3] <= 21 ? v[3] : 20) * 100 + v[2];
    static const char *const mon[12] = { "January", "February", "March", "April", "May", "June",
                                         "July", "August", "September", "October", "November",
                                         "December" };
    if (v[1] < 1 || v[1] > 12 || v[0] < 1 || v[0] > 31)
        k_snprintf(out, cap, "unknown");
    else
        k_snprintf(out, cap, "%s %d, %d", mon[v[1] - 1], v[0], year);
}

static const char SYS_PROMPT[] =
    "System: You are UniBit, a helpful assistant running on a bare-metal computer that is "
    "connected to the internet. Today is %s. You have a web search tool. If the user asks about "
    "facts, people, places, news, prices, weather or anything that may have changed, reply with "
    "exactly one line:\nSEARCH: <short search query>\nThe search results will then be given to "
    "you as a Tool message and you answer from them, briefly. For greetings, chit-chat, math, "
    "writing or coding, answer directly without searching.<|eot_id|>"
    "User: hello!<|eot_id|>Assistant: Hello! How can I help you today?<|eot_id|>"
    "User: what is 7*8?<|eot_id|>Assistant: 7 * 8 = 56.<|eot_id|>"
    "User: what is the population of Tokyo?<|eot_id|>Assistant: SEARCH: Tokyo population<|eot_id|>"
    "Tool: [1] Tokyo: Tokyo is the capital of Japan. The city proper has a population of about "
    "14 million, and the Greater Tokyo Area, with about 37 million people, is the most populous "
    "metropolitan area in the world.<|eot_id|>"
    "Assistant: Tokyo has about 14 million people in the city itself, and about 37 million in the "
    "Greater Tokyo Area.<|eot_id|>";

static int ensure_system_prompt(void)
{
    if (!g_web || g_sys_pos > 0)
        return 1;
    static char sys[2048];
    static int32_t t[1024];
    char date[32];
    rtc_date(date, sizeof(date));
    k_snprintf(sys, sizeof(sys), SYS_PROMPT, date);
    rewind_context();
    if (g_m.pos != 0)
        reset_context();
    int n = 0;
    if (g_m.tok.bos >= 0)
        t[n++] = g_m.tok.bos;
    n += encode_marked(sys, t + n, (int)ARRAY_SIZE(t) - n);
    if (n + 64 >= g_m.n_ctx) {
        g_web = 0;      /* context too small for tools */
        return 1;
    }
    con_set_color(COL_DIM);
    kprintf("  (loading the web-tool system prompt into the KV cache: %d tokens, once)\n", n);
    con_set_color(COL_TEXT);
    if (!prefill(t, n, "system prompt")) {
        con_set_color(COL_WARN);
        kprintf("  (interrupted - the system prompt will load with the next message)\n");
        con_set_color(COL_TEXT);
        return 0;
    }
    g_sys_pos = g_m.pos;
    g_sys_nhist = g_nhist;
    return 1;
}

/* ------------------------------------------------------------- web tool */
static void squash_ws(char *s)
{
    char *o = s, *start = s;
    int sp = 0;
    for (; *s; s++) {
        if (*s == '\n' || *s == '\r' || *s == '\t' || *s == ' ') {
            sp = 1;
            continue;
        }
        if (sp && o != start)
            *o++ = ' ';
        sp = 0;
        *o++ = *s;
    }
    *o = 0;
}

static char *strchr_k(char *s, char c)
{
    for (; *s; s++)
        if (*s == c)
            return s;
    return 0;
}

/* copy at most `max` bytes ending at a word boundary, append "..." if cut */
static size_t clip_words(char *dst, size_t cap, const char *src, size_t max)
{
    size_t n = strlen(src);
    if (max > cap - 4)
        max = cap - 4;
    if (n <= max) {
        memcpy(dst, src, n + 1);
        return n;
    }
    size_t k = max;
    while (k > max / 2 && src[k] != ' ')
        k--;
    memcpy(dst, src, k);
    memcpy(dst + k, "...", 4);
    return k + 3;
}

static void host_of(const char *url, char *out, size_t cap)
{
    url_t u;
    if (url_parse(url, &u))
        k_snprintf(out, cap, "%.40s", url);
    else
        k_snprintf(out, cap, "%s", u.host);
}

static void fmt_num(double v, char *out, size_t cap)
{
    double a = v < 0 ? -v : v;
    if (a < 1e15 && (double)(int64_t)v == v) {
        char d[24];
        int n = k_snprintf(d, sizeof(d), "%ld", (int64_t)(a));
        size_t o = 0;
        if (v < 0 && o + 1 < cap)
            out[o++] = '-';
        for (int i = 0; i < n && o + 2 < cap; i++) {   /* 7006652 -> 7,006,652 */
            if (i && (n - i) % 3 == 0 && a >= 10000)
                out[o++] = ',';
            out[o++] = d[i];
        }
        out[o] = 0;
        return;
    }
    if (a >= 1e15) {                    /* scientific: kfmt %f is 64-bit only */
        int e = 0;
        double m = a;
        while (m >= 10) {
            m /= 10;
            e++;
        }
        k_snprintf(out, cap, "%s%.6fe+%d", v < 0 ? "-" : "", m, e);
        return;
    }
    k_snprintf(out, cap, "%.6f", v);
    size_t n = strlen(out);
    while (n > 1 && out[n - 1] == '0')
        out[--n] = 0;
    if (n && out[n - 1] == '.')
        out[--n] = 0;
}

/* run the search and format the Tool message for the model; 0 if cancelled.
 * Pure arithmetic never goes to the network: it is evaluated exactly. */
static int tool_search(const char *q, char *out, size_t cap)
{
    double val;
    if (calc_eval(q, &val)) {
        char num[48];
        fmt_num(val, num, sizeof(num));
        con_set_color(COL_DIM);
        kprintf("  \xe2\x8e\xbf calculator: %s = %s\n", q, num);
        con_set_color(COL_TEXT);
        k_snprintf(out, cap, "Calculator: %s = %s", q, num);
        return 1;
    }
    web_result_t res[5];
    const char *eng = "?";
    char err[200];
    uint64_t t0 = rdtsc();
    update_status("web search");
    int k = web_search(q, res, 4, &eng, err, sizeof(err));
    double dt = tsc_seconds(rdtsc() - t0);
    con_set_color(COL_DIM);
    if (k == NET_ERR_CANCEL) {
        kprintf("  \xe2\x8e\xbf search cancelled\n");
        con_set_color(COL_TEXT);
        return 0;
    }
    if (k <= 0) {
        kprintf("  \xe2\x8e\xbf search failed: %s\n", k == 0 ? "no results" : err);
        k_snprintf(out, cap, "The web search for \"%s\" %s. Answer from your own knowledge and say "
                   "that it could not be checked online.", q, k == 0 ? "found nothing" : "failed");
        con_set_color(COL_TEXT);
        return 1;
    }
    kprintf("  \xe2\x8e\xbf %d results from %s in %.1f s\n", k, eng, dt);
    size_t n = 0;
    int shown = k < 3 ? k : 3;
    for (int i = 0; i < shown && n + 64 < cap; i++) {
        char host[64], snip[400];
        host_of(res[i].url, host, sizeof(host));
        kprintf("    [%d] %.70s \xc2\xb7 %s\n", i + 1, res[i].title, host);
        squash_ws(res[i].snippet);
        squash_ws(res[i].title);
        clip_words(snip, sizeof(snip), res[i].snippet, 260);
        n += (size_t)k_snprintf(out + n, cap - n, "%s[%d] %s: %s", i ? "\n" : "", i + 1,
                                res[i].title, snip);
        if (k == 1)     /* a single direct answer (e.g. weather): show it */
            kprintf("        %.150s\n", snip);
    }
    con_set_color(COL_TEXT);
    return 1;
}

/* a URL in the user's message: fetch it and hand the model an excerpt */
static int tool_fetch_url(const char *line, char *out, size_t cap)
{
    const char *u = strstr(line, "https://");
    if (!u)
        u = strstr(line, "http://");
    if (!u)
        return 0;
    char url[512];
    size_t n = 0;
    while (u[n] && u[n] != ' ' && n + 1 < sizeof(url)) {
        url[n] = u[n];
        n++;
    }
    while (n && (url[n - 1] == '.' || url[n - 1] == ',' || url[n - 1] == ')' || url[n - 1] == '?'))
        n--;
    url[n] = 0;
    char err[200];
    con_set_color(COL_AGENT);
    con_write("\xe2\x8f\xba ");
    con_set_color(COL_TEXT);
    kprintf("Fetching %s\n", url);
    update_status("fetching");
    uint64_t t0 = rdtsc();
    int len = web_fetch(url, g_webtext, sizeof(g_webtext), err, sizeof(err));
    con_set_color(COL_DIM);
    if (len < 0) {
        kprintf("  \xe2\x8e\xbf fetch failed: %s\n", err);
        k_snprintf(out, cap, "Fetching %s failed (%s).", url, err);
    } else {
        kprintf("  \xe2\x8e\xbf %d chars of text in %.1f s\n", len, tsc_seconds(rdtsc() - t0));
        squash_ws(g_webtext);
        char ex[1300];
        clip_words(ex, sizeof(ex), g_webtext, 1200);
        k_snprintf(out, cap, "Text of %s:\n%s", url, ex);
    }
    con_set_color(COL_TEXT);
    return 1;
}

/* ------------------------------------------------------------- generation */
enum { GEN_STOP, GEN_TOOL, GEN_MAX, GEN_INTR, GEN_CTX };

typedef struct {
    int gen;
    double secs;
} gen_stats_t;

/* stream one assistant message.  With allow_tool, output is held back while
 * it could still be "SEARCH:"; a tool call is collected into q, not shown. */
static int generate(int allow_tool, char *q, size_t qcap, gen_stats_t *st)
{
    static const char TAG[] = "SEARCH:";
    char held[160];
    size_t nheld = 0;
    int holding = allow_tool, tool = 0, first = 1, rc = GEN_MAX, gen = 0;
    uint64_t t0 = rdtsc();
    while (gen < g_max_new) {
        int tok = bitnet_sample(&g_m, &g_s, g_hist, g_nhist);
        if (tok == g_m.tok.eot || tok == g_m.tok.eos) {
            g_pending = tok;    /* closes the turn in the KV cache next time */
            rc = tool ? GEN_TOOL : GEN_STOP;
            break;
        }
        uint32_t len;
        const uint8_t *pc = tok_piece(&g_m.tok, tok, &len);
        if (g_chat && first)    /* trim the space the template leaves */
            while (len && *pc == ' ') {
                pc++;
                len--;
            }
        if (len)
            first = 0;
        gen++;
        if (g_m.pos + 2 >= g_m.n_ctx) {
            g_pending = -1;
            rc = GEN_CTX;
            break;
        }
        feed(tok, 1);
        if (holding) {
            for (uint32_t i = 0; i < len && nheld + 1 < sizeof(held); i++)
                held[nheld++] = (char)pc[i];
            held[nheld] = 0;
            if (!tool) {
                size_t m = nheld < 7 ? nheld : 7;
                if (memcmp(held, TAG, m)) {
                    holding = 0;            /* plain answer: release what we held */
                    con_write_n(held, nheld);
                } else if (nheld >= 7) {
                    tool = 1;
                }
            }
            if (tool) {
                char *nl = strchr_k(held + 7, '\n');
                if (nl || nheld >= 120) {
                    if (nl)
                        *nl = 0;
                    g_pending = g_m.tok.eot;
                    rc = GEN_TOOL;
                    break;
                }
            }
        } else {
            con_write_n((const char *)pc, len);
        }
        double dt = tsc_seconds(rdtsc() - t0);
        g_last_tps = dt > 0 ? gen / dt : 0;
        if ((gen & 3) == 0)
            update_status("generating");
        if (con_interrupt_pending()) {
            rc = GEN_INTR;
            break;
        }
    }
    if (holding && !tool)
        con_write_n(held, nheld);
    if (tool) {
        const char *s = held + 7;
        while (*s == ' ')
            s++;
        k_snprintf(q, qcap, "%s", s);
        size_t l = strlen(q);
        while (l && (q[l - 1] == ' ' || q[l - 1] == '"' || q[l - 1] == '.'))
            q[--l] = 0;
        if (!l)
            rc = GEN_STOP;   /* empty query: treat as an (odd) answer */
        else
            rc = GEN_TOOL;
    }
    if (rc != GEN_STOP && rc != GEN_TOOL && g_chat)
        g_pending = g_m.tok.eot;
    st->gen += gen;
    st->secs += tsc_seconds(rdtsc() - t0);
    return rc;
}

/* make room for n more tokens; returns 0 if they cannot fit at all */
static int ensure_room(int n)
{
    if (g_m.pos + n + 16 < g_m.n_ctx)
        return 1;
    return 0;
}

static int user_prompt(const char *line, const char *tooltext, int32_t *prompt, int max)
{
    int n = build_turn("User", line, prompt, max);
    if (tooltext && g_chat) {
        n--;                        /* drop "Assistant: " back to the EOT */
        while (n > 0 && prompt[n - 1] != g_m.tok.eot)
            n--;
        n += tok_encode(&g_m.tok, "Tool: ", 6, prompt + n, max - n);
        n += tok_encode(&g_m.tok, tooltext, strlen(tooltext), prompt + n, max - 16 - n);
        prompt[n++] = g_m.tok.eot;
        n += tok_encode(&g_m.tok, "Assistant: ", 11, prompt + n, max - n);
    }
    return n;
}

static void turn(const char *line)
{
    static int32_t prompt[LINE_MAX_LEN * 2 + 1024];
    static char tooltext[2048];
    if (!ensure_system_prompt())
        return;

    /* the user's message, plus the page text if it contains a URL */
    int fetched = g_web && tool_fetch_url(line, tooltext, sizeof(tooltext));
    int n = user_prompt(line, fetched ? tooltext : 0, prompt, (int)ARRAY_SIZE(prompt));
    if (!ensure_room(n)) {
        con_set_color(COL_WARN);
        kprintf("  (context full - starting a fresh conversation)\n");
        con_set_color(COL_TEXT);
        rewind_context();
        n = user_prompt(line, fetched ? tooltext : 0, prompt, (int)ARRAY_SIZE(prompt));
        if (!ensure_room(n)) {
            con_set_color(COL_ERR);
            kprintf("  prompt too long for the context window\n");
            con_set_color(COL_TEXT);
            return;
        }
    }
    int pending0 = g_pending;     /* restored if the prefill is interrupted */
    g_pending = -1;

    update_status("prefill");
    uint64_t t0 = rdtsc();
    if (!prefill(prompt, n, "prefill")) {
        g_pending = pending0;
        con_set_color(COL_WARN);
        kprintf("  (interrupted)\n");
        con_set_color(COL_TEXT);
        update_status("idle");
        return;
    }
    double tpre = tsc_seconds(rdtsc() - t0);
    int npre = n;

    con_set_color(COL_AGENT);
    con_write("\xe2\x8f\xba ");     /* ⏺ */
    con_set_color(COL_TEXT);
    if (!g_chat) {
        con_set_color(COL_DIM);
        con_write(line);
        con_set_color(COL_TEXT);
    }
    gen_stats_t st = { 0, 0 };
    int searches = 0, rc;
    char q[160];
    float temp0 = g_s.temperature;
    for (;;) {
        /* answers grounded in tool output are sampled cooler so names and
         * numbers are copied faithfully */
        if (searches)
            g_s.temperature = temp0 < 0.3f ? temp0 : 0.3f;
        rc = generate(g_web && searches < 2, q, sizeof(q), &st);
        if (rc != GEN_TOOL)
            break;
        searches++;
        double cv;
        con_set_color(COL_TEXT);
        kprintf("%s", calc_eval(q, &cv) ? "Calculating: " : "Searching the web: ");
        con_set_color(COL_USER);
        kprintf("%s\n", q);
        con_set_color(COL_TEXT);
        if (!tool_search(q, tooltext, sizeof(tooltext))) {
            g_pending = g_m.tok.eot;
            rc = GEN_INTR;
            break;
        }
        n = build_turn("Tool", tooltext, prompt, (int)ARRAY_SIZE(prompt));
        if (!ensure_room(n + 64)) {
            con_set_color(COL_WARN);
            kprintf("  (no room left in the context for the results - /clear and ask again)\n");
            g_pending = g_m.tok.eot;
            rc = GEN_CTX;
            break;
        }
        g_pending = -1;
        update_status("reading results");
        uint64_t t1 = rdtsc();
        if (!prefill(prompt, n, "reading results")) {
            g_pending = g_m.tok.eot;
            rc = GEN_INTR;
            break;
        }
        tpre += tsc_seconds(rdtsc() - t1);
        npre += n;
        con_set_color(COL_AGENT);
        con_write("\xe2\x8f\xba ");
        con_set_color(COL_TEXT);
        if (con_interrupt_pending()) {
            rc = GEN_INTR;
            break;
        }
    }
    g_s.temperature = temp0;
    g_last_tps = st.secs > 0 ? st.gen / st.secs : 0;
    g_turns++;
    g_total_gen += (uint64_t)st.gen;

    con_putc('\n');
    con_set_color(COL_DIM);
    kprintf("  \xe2\x8e\xbf %d tok \xc2\xb7 %.2f tok/s \xc2\xb7 prefill %d tok %.2f s (%.1f tok/s) "
            "\xc2\xb7 ctx %d/%d%s%s\n",
            st.gen, g_last_tps, npre, tpre, tpre > 0 ? npre / tpre : 0.0, g_m.pos, g_m.n_ctx,
            searches ? " \xc2\xb7 web" : "",
            rc == GEN_INTR ? " \xc2\xb7 interrupted" : rc == GEN_CTX ? " \xc2\xb7 context full"
            : rc == GEN_MAX ? " \xc2\xb7 max tokens" : "");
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

static void cmd_search(const char *q)
{
    web_result_t res[5];
    const char *eng = "?";
    char err[200];
    con_set_color(COL_DIM);
    update_status("searching");
    int k = web_search(q, res, 5, &eng, err, sizeof(err));
    if (k < 0) {
        con_set_color(COL_ERR);
        kprintf("  search failed: %s\n", err);
    } else {
        kprintf("  %d results (%s)\n", k, eng);
        for (int i = 0; i < k; i++) {
            con_set_color(COL_TEXT);
            kprintf("  [%d] %s\n", i + 1, res[i].title);
            con_set_color(COL_DIM);
            kprintf("      %s\n      %.300s\n", res[i].url, res[i].snippet);
        }
    }
    con_set_color(COL_TEXT);
    update_status("idle");
}

static void cmd_fetch(const char *url)
{
    char err[200];
    con_set_color(COL_DIM);
    update_status("fetching");
    uint64_t t0 = rdtsc();
    int n = web_fetch(url, g_webtext, sizeof(g_webtext), err, sizeof(err));
    if (n < 0) {
        con_set_color(COL_ERR);
        kprintf("  fetch failed: %s\n", err);
    } else {
        kprintf("  %d chars of text in %.2f s%s%s\n", n, tsc_seconds(rdtsc() - t0), err[0] ? " - " : "", err);
        con_set_color(COL_TEXT);
        con_write_n(g_webtext, (size_t)(n < 1500 ? n : 1500));
        if (n > 1500)
            kprintf("\n  ... (%d more chars)", n - 1500);
        con_putc('\n');
    }
    con_set_color(COL_TEXT);
    update_status("idle");
}

/* diagnostic: raw HTTP(S) GET with size, hash and timing */
static void cmd_get(const char *url)
{
    http_resp_t r;
    size_t cap;
    uint8_t *buf = web_scratch(&cap);
    update_status("downloading");
    netp_cancel_reset();
    int rc = http_get(url, buf, cap, &r, 60000);
    con_set_color(rc ? COL_ERR : COL_DIM);
    if (rc) {
        kprintf("  GET failed (%d): %s\n", rc, r.err);
    } else {
        uint8_t h[32];
        char hex[65];
        sha256(r.body, r.len, h);
        for (int i = 0; i < 32; i++)
            k_snprintf(hex + 2 * i, 3, "%02x", h[i]);
        kprintf("  GET status=%d bytes=%zu%s ms=%u redirects=%d tls=%s\n  sha256=%s\n", r.status,
                r.len, r.truncated ? " (truncated)" : "", r.ms, r.redirects,
                r.tls_suite ? tls_suite_name(r.tls_suite) : "none", hex);
    }
    con_set_color(COL_TEXT);
    update_status("idle");
}

static int command(const char *c)
{
    if (!strcmp(c, "/help") || !strcmp(c, "/?")) {
        help();
    } else if (!strcmp(c, "/clear")) {
        if (g_sys_pos > 0) {
            rewind_context();
            con_set_color(COL_OK);
            kprintf("  context cleared (kept the %d-token system prompt in the KV cache)\n", g_sys_pos);
        } else {
            reset_context();
            con_set_color(COL_OK);
            kprintf("  context cleared (KV-cache re-allocated, %lu MiB in use)\n", mem_used() >> 20);
        }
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
    } else if (!strcmp(c, "/web on") || !strcmp(c, "/web off")) {
        int on = !strcmp(c, "/web on");
        if (on && (!g_chat || !g_net.up)) {
            kprintf("  web tool needs the chat model and a network (see /net)\n");
        } else if (on != g_web) {
            g_web = on;
            reset_context();     /* the system prompt changes */
            kprintf("  web tool %s (conversation reset)\n", on ? "on" : "off");
        }
    } else if (!strcmp(c, "/net")) {
        con_set_color(COL_DIM);
        net_info();
        con_set_color(COL_TEXT);
    } else if (!strcmp(c, "/usb")) {
        con_set_color(COL_DIM);
        usb_poll();
        usb_info();
        con_set_color(COL_TEXT);
    } else if (!strcmp(c, "/dhcp")) {
        /* cable plugged in / phone tethering turned on after boot */
        con_set_color(COL_DIM);
        g_net.up = 0;
        int rc = net_retry(8000);
        char ip[16];
        ip_to_str(g_net.ip, ip);
        if (rc)
            kprintf("  no address: %s\n", net_strerror(rc));
        else
            kprintf("  %s: %s\n", g_net.nic_desc, ip);
        con_set_color(COL_TEXT);
    } else if (!strncmp(c, "/ping ", 6)) {
        con_set_color(COL_DIM);
        net_ping(c + 6, 4);
        con_set_color(COL_TEXT);
    } else if (!strncmp(c, "/search ", 8)) {
        cmd_search(c + 8);
    } else if (!strncmp(c, "/get ", 5)) {
        cmd_get(c + 5);
    } else if (!strncmp(c, "/fetch ", 7)) {
        cmd_fetch(c + 7);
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
    int ctx = kcmdline_get("ctx", b, sizeof(b)) ? (int)k_atol(b) : 2048;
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
    g_web = g_chat && g_net.up && !(kcmdline_get("web", b, sizeof(b)) && !strcmp(b, "0"));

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
