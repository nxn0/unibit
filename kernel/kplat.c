/* kernel/kplat.c - bare-metal implementation of nn/kplat.h */
#include "../nn/kplat.h"
#include "mem.h"
#include "console.h"
#include "../arch/x86_64/cpu.h"
#include "../arch/x86_64/smp.h"

void *kplat_alloc(size_t size) { return bump_alloc(size, 64); }
void *kplat_alloc_raw(size_t size) { return bump_alloc_raw(size, 64); }

static void kp_out(char c, void *ctx)
{
    (void)ctx;
    con_putc(c);
}

void kplat_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    k_vformat(kp_out, 0, fmt, ap);
    va_end(ap);
}

uint64_t kplat_cycles(void) { return rdtsc(); }
double kplat_seconds(uint64_t c) { return tsc_seconds(c); }

void kplat_parallel_for(int64_t n, int64_t chunk, kplat_par_fn fn, void *ctx)
{
    smp_parallel_for(n, chunk, fn, ctx);
}

int kplat_ncpus(void) { return smp_ncpus(); }
