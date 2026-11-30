/* arch/x86_64/cpu.c - CPUID feature detection, TSC calibration, PIC, halt */
#include "cpu.h"
#include "../../kernel/lib.h"
#include "../../drivers/vga.h"

cpu_info_t g_cpu;
uint64_t g_tsc_hz = 1000000000ull;

static uint64_t xgetbv0(void)
{
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
}

void cpu_detect(void)
{
    uint32_t a, b, c, d, maxl, maxe;
    cpuid(0, 0, &maxl, &b, &c, &d);
    memcpy(g_cpu.vendor + 0, &b, 4);
    memcpy(g_cpu.vendor + 4, &d, 4);
    memcpy(g_cpu.vendor + 8, &c, 4);
    g_cpu.vendor[12] = 0;

    cpuid(1, 0, &a, &b, &c, &d);
    g_cpu.sse2 = (d >> 26) & 1;
    g_cpu.sse3 = c & 1;
    g_cpu.ssse3 = (c >> 9) & 1;
    g_cpu.fma = (c >> 12) & 1;
    g_cpu.sse41 = (c >> 19) & 1;
    g_cpu.xsave = (c >> 26) & 1;
    g_cpu.osxsave = (c >> 27) & 1;
    g_cpu.avx = (c >> 28) & 1;
    g_cpu.f16c = (c >> 29) & 1;
    g_cpu.hypervisor = (c >> 31) & 1;
    if (maxl >= 7) {
        cpuid(7, 0, &a, &b, &c, &d);
        g_cpu.avx2 = (b >> 5) & 1;
    }
    if (g_cpu.osxsave)
        g_cpu.os_avx = (xgetbv0() & 6) == 6;
    if (!g_cpu.os_avx) {
        g_cpu.avx = g_cpu.avx2 = g_cpu.fma = 0;
    }

    if (g_cpu.hypervisor) {
        char sig[13];
        cpuid(0x40000000u, 0, &a, &b, &c, &d);
        memcpy(sig + 0, &b, 4);
        memcpy(sig + 4, &c, 4);
        memcpy(sig + 8, &d, 4);
        sig[12] = 0;
        g_cpu.tcg = !strcmp(sig, "TCGTCGTCGTCG");
    }

    cpuid(0x80000000u, 0, &maxe, &b, &c, &d);
    if (maxe >= 0x80000001u) {
        cpuid(0x80000001u, 0, &a, &b, &c, &d);
        g_cpu.pdpe1gb = (d >> 26) & 1;
    }
    g_cpu.brand[0] = 0;
    if (maxe >= 0x80000004u) {
        uint32_t *p = (uint32_t *)g_cpu.brand;
        for (uint32_t l = 0; l < 3; l++)
            cpuid(0x80000002u + l, 0, &p[l * 4 + 0], &p[l * 4 + 1], &p[l * 4 + 2], &p[l * 4 + 3]);
        g_cpu.brand[48] = 0;
        /* trim leading spaces */
        char *s = g_cpu.brand;
        while (*s == ' ')
            s++;
        if (s != g_cpu.brand)
            memmove(g_cpu.brand, s, strlen(s) + 1);
    }
}

/* PIT channel 2 one-shot gate on port 0x61 -> measure TSC over ~50 ms */
void tsc_calibrate(void)
{
    const uint32_t pit_hz = 1193182;
    const uint16_t ticks = 59659;  /* ~50 ms */
    uint8_t p61 = inb(0x61);
    outb(0x61, (uint8_t)((p61 & ~0x02) | 0x01)); /* gate on, speaker off */
    outb(0x43, 0xB0);                            /* ch2, lo/hi, mode 0 */
    outb(0x42, ticks & 0xFF);
    outb(0x42, ticks >> 8);
    /* restart the one-shot by toggling the gate */
    p61 = inb(0x61);
    outb(0x61, (uint8_t)(p61 & ~0x01));
    outb(0x61, (uint8_t)(p61 | 0x01));
    uint64_t t0 = rdtsc();
    uint64_t guard = 0;
    while (!(inb(0x61) & 0x20)) {
        if (++guard > 200000000ull)
            break;
    }
    uint64_t t1 = rdtsc();
    outb(0x61, p61 & ~0x03);
    if (t1 > t0 && guard <= 200000000ull)
        g_tsc_hz = (t1 - t0) * pit_hz / ticks;
}

double tsc_seconds(uint64_t cycles) { return (double)cycles / (double)g_tsc_hz; }

void pic_disable(void)
{
    /* remap the 8259 PICs to 0x20/0x28 (away from exceptions) then mask all */
    outb(0x20, 0x11); io_wait();
    outb(0xA0, 0x11); io_wait();
    outb(0x21, 0x20); io_wait();
    outb(0xA1, 0x28); io_wait();
    outb(0x21, 0x04); io_wait();
    outb(0xA1, 0x02); io_wait();
    outb(0x21, 0x01); io_wait();
    outb(0xA1, 0x01); io_wait();
    outb(0x21, 0xFF);
    outb(0xA1, 0xFF);
}

void machine_halt(int code)
{
    vga_flush(1);   /* the shadow buffer may hold the last (crash) lines */
    /* QEMU -device isa-debug-exit,iobase=0xf4: exit status = (code << 1) | 1 */
    outl(0xF4, (uint32_t)code);
    /* ACPI-less fallback for QEMU's PIIX4 PM (works on -M pc) */
    outw(0x604, 0x2000);
    cpu_halt_forever();
}
