/* kernel/multiboot.h - Multiboot1/Multiboot2 boot information parsing */
#ifndef UNIBIT_MULTIBOOT_H
#define UNIBIT_MULTIBOOT_H

#include <stdint.h>

#define MB1_BOOT_MAGIC 0x2BADB002u
#define MB2_BOOT_MAGIC 0x36D76289u
#define BOOT_MAX_MODULES 8

typedef struct {
    uint64_t start, end;
    const char *cmdline;
} boot_module_t;

typedef struct {
    int protocol;               /* 1 or 2, 0 = unknown */
    const char *cmdline;
    const char *loader;
    boot_module_t mods[BOOT_MAX_MODULES];
    int n_mods;
    uint64_t mem_total;         /* usable RAM from the memory map */
    uint64_t info_start, info_end;
} boot_info_t;

/* finds the multiboot2 framebuffer tag (before anything else is set up) */
int boot_find_framebuffer(uint32_t magic, uint64_t info, void *vga_fb /* vga_fb_t* */);

/* parses the info block, feeds the memory map into mem_add_free()/reserve() */
int boot_parse(uint32_t magic, uint64_t info, boot_info_t *out);

#endif
