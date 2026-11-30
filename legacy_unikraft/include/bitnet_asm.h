#ifndef BITNET_ASM_H
#define BITNET_ASM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 if CPUID indicates SSSE3 support, 0 otherwise. */
int bitnet_cpu_has_ssse3(void);

/*
 * Computes raw BitNet I2_S dot product: sum_{i=0}^{n-1} q_w[i] * act_q8[i]
 * where q_w[i] in {0, 1, 2} (encoding ternary weights {-1, 0, +1}) is packed
 * in BitNet's 128-element interleaved I2_S layout (32 bytes per 128 weights).
 * Requires n to be a multiple of 128.
 */
int32_t bitnet_i2s_dot_ssse3(const uint8_t *packed_w, const int8_t *act_q8, int32_t n);

/* Returns total bytes read from QEMU TSC (rdtsc) for cycle timing. */
uint64_t bitnet_rdtsc(void);

#ifdef __cplusplus
}
#endif

#endif /* BITNET_ASM_H */
