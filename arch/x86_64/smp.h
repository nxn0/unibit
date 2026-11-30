/* arch/x86_64/smp.h - multi-core bring-up and a lock-free parallel_for */
#ifndef UNIBIT_SMP_H
#define UNIBIT_SMP_H

#include <stdint.h>

typedef void (*par_fn_t)(void *ctx, int64_t start, int64_t end);

int  smp_init(int max_cpus);    /* returns total online CPUs (BSP + APs) */
int  smp_ncpus(void);
/* run fn over [0, n) in chunks on every online CPU, returns when all done */
void smp_parallel_for(int64_t n, int64_t chunk, par_fn_t fn, void *ctx);

#endif
