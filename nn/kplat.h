/* nn/kplat.h - the only platform surface the inference engine depends on.
 * Implemented by kernel/kplat.c (bare metal) and scripts/host/host_main.c
 * (hosted Linux test harness). */
#ifndef UNIBIT_KPLAT_H
#define UNIBIT_KPLAT_H

#include <stddef.h>
#include <stdint.h>
#include "../kernel/lib.h"

void    *kplat_alloc(size_t size);          /* 64-byte aligned, zeroed, never freed */
void    *kplat_alloc_raw(size_t size);      /* same, contents undefined: only for
                                               buffers fully written before read */
void     kplat_log(const char *fmt, ...);
uint64_t kplat_cycles(void);
double   kplat_seconds(uint64_t cycles);
/* data-parallel loop over [0, n) in `chunk`-sized pieces on all CPUs */
typedef void (*kplat_par_fn)(void *ctx, int64_t start, int64_t end);
void     kplat_parallel_for(int64_t n, int64_t chunk, kplat_par_fn fn, void *ctx);
int      kplat_ncpus(void);

#endif
