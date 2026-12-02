/* kernel/kmain.c - UniBit bring-up: console, CPU features, memory, model */
#include "lib.h"
#include "mem.h"
#include "console.h"
#include "multiboot.h"
#include "agent.h"
#include "../arch/x86_64/cpu.h"
#include "../arch/x86_64/smp.h"
#include "../nn/ops.h"
#include "../net/stack.h"
#include "../net/netapi.h"
#include "../net/crypto.h"
#include "../drivers/vga.h"
#include "../drivers/nic.h"

extern char __kernel_start[], __kernel_end[];
extern uint64_t boot_mapped_bytes, boot_huge_1g;
extern const uint8_t model_blob_start[], model_blob_end[];

static boot_info_t g_boot;

/* look for "key=value" in the kernel command line */
const char *kcmdline_get(const char *key, char *out, int max)
{
    const char *c = g_boot.cmdline;
    size_t kl = strlen(key);
    while (c && *c) {
        while (*c == ' ')
            c++;
        if (!strncmp(c, key, kl) && c[kl] == '=') {
            c += kl + 1;
            int n = 0;
            while (*c && *c != ' ' && n < max - 1)
                out[n++] = *c++;
            out[n] = 0;
            return out;
        }
        while (*c && *c != ' ')
            c++;
    }
    return 0;
}

static void ok(const char *what)
{
    con_set_color(COL_OK);
    con_write("  \xe2\x9c\x93 ");   /* ✓ */
    con_set_color(COL_TEXT);
    con_write(what);
}

void kmain(uint32_t magic, uint32_t info)
{
    /* UEFI has no VGA text mode: GRUB hands over a GOP framebuffer instead */
    vga_fb_t fb;
    if (!boot_find_framebuffer(magic, info, &fb))
        vga_use_framebuffer(&fb);
    con_init();
    pic_disable();
    idt_init();
    con_clear();
    con_status(" UniBit  booting...", 0);

    con_set_color(COL_DIM);
    kprintf("UniBit bare-metal x86_64 unikernel - boot log\n");
    con_set_color(COL_TEXT);

    if (boot_parse(magic, info, &g_boot)) {
        con_set_color(COL_ERR);
        kprintf("  not booted by a multiboot loader (magic %x)\n", magic);
        machine_halt(2);
    }
    mem_reserve((uint64_t)__kernel_start, (uint64_t)(__kernel_end - __kernel_start));
    mem_finalize(boot_mapped_bytes);
    ok("");
    kprintf("multiboot%d  loader: %s  cmdline: '%s'\n", g_boot.protocol,
            g_boot.loader ? g_boot.loader : "?", g_boot.cmdline ? g_boot.cmdline : "");
    ok("");
    kprintf("display: %s\n", vga_describe());
    ok("");
    kprintf("long mode, identity map %lu GiB with %s pages, RAM %lu MiB, free %lu MiB\n",
            boot_mapped_bytes >> 30, boot_huge_1g ? "1 GiB" : "2 MiB",
            g_boot.mem_total >> 20, mem_total_free() >> 20);

    cpu_detect();
    tsc_calibrate();
    ok("");
    kprintf("%s  [%s]  TSC %lu MHz\n", g_cpu.brand[0] ? g_cpu.brand : "unknown CPU",
            g_cpu.vendor, g_tsc_hz / 1000000);
    ok("");
    kprintf("SIMD: SSE2=%d SSSE3=%d AVX=%d AVX2=%d FMA=%d F16C=%d (XCR0 AVX state %s)\n",
            g_cpu.sse2, g_cpu.ssse3, g_cpu.avx, g_cpu.avx2, g_cpu.fma, g_cpu.f16c,
            g_cpu.os_avx ? "on" : "off");

    char opt[32];
    int want_cpus = kcmdline_get("smp", opt, sizeof(opt)) ? (int)k_atol(opt) : 64;
    int ncpu = smp_init(want_cpus);
    ok("");
    kprintf("SMP: %d CPU%s online (LAPIC INIT-SIPI-SIPI, parallel matvec)\n", ncpu,
            ncpu > 1 ? "s" : "");

    int cfail = crypto_selftest();
    int nrc = net_init();
    char ips[16], gws[16];
    ip_to_str(g_net.ip, ips);
    ip_to_str(g_net.gw, gws);
    if (g_net.up) {
        ok("");
        kprintf("network: %s, %s %s gw %s%s\n", g_net.nic_desc, g_net.dhcp ? "DHCP" : "static", ips,
                gws, cfail ? "" : ", TLS 1.3 crypto self-test OK");
    } else {
        con_set_color(g_net.nic ? COL_WARN : COL_DIM);
        if (!g_net.nic) {
            kprintf("  - network: no supported NIC, web tools disabled (/net lists what's there)\n");
        } else if (!nic_link_up()) {
            kprintf("  - network: %s, no link (cable unplugged?) - retried on first use\n",
                    g_net.nic_desc);
        } else {
            kprintf("  - network: %s, no DHCP answer - retried on first use\n"
                    "    (or boot with ip=a.b.c.d/24 gw=a.b.c.d dns=a.b.c.d)\n", g_net.nic_desc);
        }
        con_set_color(COL_TEXT);
        (void)nrc;
    }
    if (cfail) {
        con_set_color(COL_ERR);
        kprintf("  crypto self-test FAILED (%d) - TLS disabled\n", cfail);
        con_set_color(COL_TEXT);
    }

    simd_level_t lvl = ops_init(g_cpu.sse2, g_cpu.ssse3, g_cpu.avx, g_cpu.avx2);
    /* QEMU TCG: emulator-tuned integer kernels (bit-identical); tcg=0|1 overrides */
    int tcg = kcmdline_get("tcg", opt, sizeof(opt)) ? (int)k_atol(opt) : g_cpu.tcg;
    ops_set_tcg(tcg);
    if (kcmdline_get("simd", opt, sizeof(opt))) {
        simd_level_t want = !strcmp(opt, "scalar") ? SIMD_SCALAR : !strcmp(opt, "sse2") ? SIMD_SSE2
                          : !strcmp(opt, "ssse3") ? SIMD_SSSE3 : SIMD_AVX2;
        if (ops_set_level(want))
            lvl = want;
    }
    int fails = ops_selftest();
    if (fails) {
        con_set_color(COL_ERR);
        kprintf("  SIMD kernel self-test FAILED (%d mismatches)\n", fails);
        con_set_color(COL_TEXT);
    }
    ok("");
    kprintf("ternary kernels: %s (level %s)%s\n", g_ops.name, ops_level_name(lvl),
            ops_tcg() ? " - QEMU TCG detected, emulator-tuned int8 paths" : "");

    /* model: first multiboot module wins, otherwise the embedded blob */
    const uint8_t *blob = model_blob_start;
    size_t size = (size_t)(model_blob_end - model_blob_start);
    const char *src = "embedded";
    for (int i = 0; i < g_boot.n_mods; i++) {
        const uint8_t *p = (const uint8_t *)g_boot.mods[i].start;
        if (g_boot.mods[i].end - g_boot.mods[i].start > 4 && !memcmp(p, "GGUF", 4)) {
            blob = p;
            size = g_boot.mods[i].end - g_boot.mods[i].start;
            src = "multiboot module";
            break;
        }
    }
    if (size < 4 || memcmp(blob, "GGUF", 4)) {
        con_set_color(COL_ERR);
        kprintf("  no GGUF model: build with an embedded model or pass one as a module\n");
        machine_halt(4);
    }
    ok("");
    kprintf("model: %s, %lu.%lu MB at %p\n", src, (uint64_t)size / 1000000,
            ((uint64_t)size / 100000) % 10, blob);

    agent_run(blob, size);
    machine_halt(0);
}
