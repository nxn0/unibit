/* arch/x86_64/cpu.h - port I/O, CPUID, TSC, feature detection */
#ifndef UNIBIT_CPU_H
#define UNIBIT_CPU_H

#include <stdint.h>

static inline void outb(uint16_t p, uint8_t v) { __asm__ volatile("outb %0, %1" : : "a"(v), "Nd"(p)); }
static inline void outw(uint16_t p, uint16_t v) { __asm__ volatile("outw %0, %1" : : "a"(v), "Nd"(p)); }
static inline void outl(uint16_t p, uint32_t v) { __asm__ volatile("outl %0, %1" : : "a"(v), "Nd"(p)); }
static inline uint8_t inb(uint16_t p)
{
    uint8_t v;
    __asm__ volatile("inb %1, %0" : "=a"(v) : "Nd"(p));
    return v;
}
static inline void io_wait(void) { outb(0x80, 0); }

static inline void cpuid(uint32_t leaf, uint32_t sub, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d)
{
    __asm__ volatile("cpuid" : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d) : "a"(leaf), "c"(sub));
}

static inline uint64_t rdtsc(void)
{
    uint32_t lo, hi;
    __asm__ volatile("lfence; rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

static inline void cpu_relax(void) { __asm__ volatile("pause"); }
static inline void cpu_halt_forever(void)
{
    for (;;)
        __asm__ volatile("cli; hlt");
}

typedef struct {
    char vendor[13];
    char brand[49];
    int sse2, sse3, ssse3, sse41, avx, avx2, fma, f16c, xsave, osxsave, pdpe1gb;
    int os_avx;         /* XCR0 has SSE|AVX state enabled */
    int hypervisor;     /* CPUID.1:ECX[31] */
    int tcg;            /* hypervisor signature "TCGTCGTCGTCG" (QEMU emulation) */
} cpu_info_t;

extern cpu_info_t g_cpu;
void cpu_detect(void);

/* time */
extern uint64_t g_tsc_hz;
void   tsc_calibrate(void);
double tsc_seconds(uint64_t cycles);

/* interrupts / exceptions */
void idt_init(void);
void idt_set_gate(int vec, void (*handler)(void));
void pic_disable(void);

/* QEMU isa-debug-exit (if present) then halt */
void machine_halt(int code);

#endif
