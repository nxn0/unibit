/* kernel/multiboot.c - Multiboot1 (QEMU -kernel/-initrd) and Multiboot2 (GRUB)
 * boot information: command line, memory map, modules (GGUF models). */
#include "multiboot.h"
#include "mem.h"
#include "lib.h"
#include "../drivers/vga.h"

static uint32_t rd32(uint64_t a) { return *(volatile uint32_t *)a; }
static uint64_t rd64(uint64_t a) { return *(volatile uint64_t *)a; }

static void add_mmap_entry(boot_info_t *bi, uint64_t base, uint64_t len, uint32_t type)
{
    if (type == 1) {
        mem_add_free(base, len);
        bi->mem_total += len;
    }
}

static int parse_mb1(uint64_t info, boot_info_t *bi)
{
    uint32_t flags = rd32(info);
    bi->info_start = info;
    bi->info_end = info + 120;
    mem_reserve(info, 120);
    if (flags & (1u << 2))
        bi->cmdline = (const char *)(uint64_t)rd32(info + 16);
    if (flags & (1u << 9))
        bi->loader = (const char *)(uint64_t)rd32(info + 64);
    if (flags & (1u << 3)) {
        uint32_t cnt = rd32(info + 20);
        uint64_t addr = rd32(info + 24);
        mem_reserve(addr, (uint64_t)cnt * 16);
        for (uint32_t i = 0; i < cnt && bi->n_mods < BOOT_MAX_MODULES; i++) {
            boot_module_t *m = &bi->mods[bi->n_mods++];
            m->start = rd32(addr + i * 16);
            m->end = rd32(addr + i * 16 + 4);
            m->cmdline = (const char *)(uint64_t)rd32(addr + i * 16 + 8);
        }
    }
    if (flags & (1u << 6)) {
        uint32_t len = rd32(info + 44);
        uint64_t addr = rd32(info + 48);
        mem_reserve(addr, len);
        for (uint64_t p = addr; p < addr + len;) {
            uint32_t sz = rd32(p);
            add_mmap_entry(bi, rd64(p + 4), rd64(p + 12), rd32(p + 20));
            p += sz + 4;
        }
    } else if (flags & 1u) {
        /* mem_lower/mem_upper only: assume contiguous RAM above 1 MiB */
        uint64_t upper = (uint64_t)rd32(info + 8) * 1024;
        add_mmap_entry(bi, 0x100000, upper, 1);
    }
    return 0;
}

static int parse_mb2(uint64_t info, boot_info_t *bi)
{
    uint32_t total = rd32(info);
    bi->info_start = info;
    bi->info_end = info + total;
    mem_reserve(info, total);
    for (uint64_t p = info + 8; p < info + total;) {
        uint32_t type = rd32(p), size = rd32(p + 4);
        if (type == 0)
            break;
        switch (type) {
        case 1:
            bi->cmdline = (const char *)(p + 8);
            break;
        case 2:
            bi->loader = (const char *)(p + 8);
            break;
        case 3:
            if (bi->n_mods < BOOT_MAX_MODULES) {
                boot_module_t *m = &bi->mods[bi->n_mods++];
                m->start = rd32(p + 8);
                m->end = rd32(p + 12);
                m->cmdline = (const char *)(p + 16);
            }
            break;
        case 6: {
            uint32_t esz = rd32(p + 8);
            for (uint64_t e = p + 16; e + esz <= p + size; e += esz)
                add_mmap_entry(bi, rd64(e), rd64(e + 8), rd32(e + 16));
            break;
        }
        default:
            break;
        }
        p += (size + 7) & ~7u;
    }
    return 0;
}

int boot_find_framebuffer(uint32_t magic, uint64_t info, void *out)
{
    vga_fb_t *fb = out;
    if (magic != MB2_BOOT_MAGIC)
        return -1;
    uint32_t total = rd32(info);
    for (uint64_t p = info + 8; p + 8 <= info + total;) {
        uint32_t type = rd32(p), size = rd32(p + 4);
        if (type == 0 || size < 8)
            break;
        if (type == 8 && size >= 31) {
            const uint8_t *b = (const uint8_t *)p;
            memset(fb, 0, sizeof(*fb));
            fb->addr = rd64(p + 8);
            fb->pitch = rd32(p + 16);
            fb->width = rd32(p + 20);
            fb->height = rd32(p + 24);
            fb->bpp = b[28];
            fb->type = b[29];
            if (fb->type == 1) {
                /* GRUB's layout: u16 reserved, then the RGB field info at +32 */
                if (size < 38)
                    return -1;
                fb->red_pos = b[32];
                fb->red_size = b[33];
                fb->green_pos = b[34];
                fb->green_size = b[35];
                fb->blue_pos = b[36];
                fb->blue_size = b[37];
            }
            return 0;
        }
        p += (size + 7) & ~7u;
    }
    return -1;
}

int boot_parse(uint32_t magic, uint64_t info, boot_info_t *bi)
{
    memset(bi, 0, sizeof(*bi));
    int rc;
    if (magic == MB1_BOOT_MAGIC) {
        bi->protocol = 1;
        rc = parse_mb1(info, bi);
    } else if (magic == MB2_BOOT_MAGIC) {
        bi->protocol = 2;
        rc = parse_mb2(info, bi);
    } else {
        return -1;
    }
    for (int i = 0; i < bi->n_mods; i++)
        mem_reserve(bi->mods[i].start, bi->mods[i].end - bi->mods[i].start);
    /* copy strings out of loader memory (low memory is reused for the SMP
     * trampoline) */
    static char cmd[512], ldr[64];
    if (bi->cmdline) {
        size_t n = strlen(bi->cmdline);
        n = n < sizeof(cmd) - 1 ? n : sizeof(cmd) - 1;
        memcpy(cmd, bi->cmdline, n);
        cmd[n] = 0;
        bi->cmdline = cmd;
    }
    if (bi->loader) {
        size_t n = strlen(bi->loader);
        n = n < sizeof(ldr) - 1 ? n : sizeof(ldr) - 1;
        memcpy(ldr, bi->loader, n);
        ldr[n] = 0;
        bi->loader = ldr;
    }
    return rc;
}
