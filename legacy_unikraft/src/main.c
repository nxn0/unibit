#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "bitnet_asm.h"
#include "bitnet_engine.hpp"

int main(int argc, char *argv[])
{
    int exit_after = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--exit") == 0) {
            exit_after = 1;
        }
    }

    printf("============================================================\n");
    printf("  UniBit: BitNet b1.58 LLM inside Unikraft x86_64 Unikernel\n");
    printf("============================================================\n");

    if (bitnet_self_test() != 0) {
        printf("[unibit] FATAL: SSSE3 I2_S assembly kernel self-test failed!\n");
        return 1;
    }
    printf("[unibit] I2_S ASM self-test: PASS (SSSE3=%d)\n",
           bitnet_cpu_has_ssse3());

    const char *prompts[] = {
        "Unikraft:",
        "BitNet:",
        "Kernel:",
    };

    for (size_t i = 0; i < sizeof(prompts) / sizeof(prompts[0]); ++i) {
        BitNetRunStats stats = {0};
        if (bitnet_run_embedded(prompts[i], 80, &stats) != 0) {
            printf("[unibit] Inference failed for prompt %s\n", prompts[i]);
            return 1;
        }
        printf("[unibit] tok=%u calls=%lu cycles=%lu\n",
               stats.tokens_generated,
               (unsigned long)stats.matmul_calls,
               (unsigned long)stats.total_cycles);
    }

    if (exit_after) {
        printf("[unibit] BitNet unikernel execution complete.\n");
        return 0;
    }

    printf("\n[unibit] BitNet kernel active. Close QEMU window to exit.\n");
    for (;;) {
        __asm__ __volatile__("hlt");
    }
    return 0;
}
