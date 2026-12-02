/* arch/x86_64/paging.c - memory types for device memory in the boot identity
 * map. boot.S maps everything write-back with 2 MiB or 1 GiB pages; device
 * registers must be uncached and a framebuffer wants write-combining.
 *
 * On real hardware the firmware's MTRRs normally make MMIO uncached anyway,
 * but nothing guarantees it (and a 1 GiB WB page spanning RAM and MMIO is
 * undefined behaviour per the SDM), so drivers say what they need.
 *
 * PAT entry 4 (PAT=1 PCD=0 PWT=0) is reprogrammed from WB to WC; nothing else
 * uses PAT=1. A 1 GiB page that needs a different type is first split into
 * 2 MiB pages so the RAM sharing that gigabyte keeps its write-back type. */
#include "paging.h"
#include "cpu.h"


#define PTE_PWT (1ull << 3)
#define PTE_PCD (1ull << 4)
#define PTE_PS  (1ull << 7)
#define PDE_PAT (1ull << 12)    /* PAT bit position in a 2 MiB / 1 GiB entry */

static uint64_t g_split_pd[8][512] __attribute__((aligned(4096)));
static int g_nsplit, g_pat_wc;

static void pat_enable_wc(void)
{
    if (g_pat_wc)
        return;
    uint32_t a, b, c, d;
    cpuid(1, 0, &a, &b, &c, &d);
    if (!(d & (1u << 16)))
        return;
    uint32_t lo, hi;
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(0x277));
    hi = (hi & ~0xFFu) | 0x01;  /* PA4 = WC */
    __asm__ volatile("wbinvd; wrmsr" : : "a"(lo), "d"(hi), "c"(0x277) : "memory");
    g_pat_wc = 1;
}

/* page tables for device memory outside the boot identity map (64-bit BARs
 * placed above 4 GiB, e.g. by OVMF or "Above 4G decoding") */
static uint64_t g_pt_pool[24][512] __attribute__((aligned(4096)));
static int g_pt_used;

static uint64_t *new_table(void)
{
    if (g_pt_used == (int)(sizeof(g_pt_pool) / sizeof(g_pt_pool[0])))
        return 0;
    uint64_t *t = g_pt_pool[g_pt_used++];
    for (int i = 0; i < 512; i++)
        t[i] = 0;
    return t;
}

/* the 2 MiB page-directory entry for p, creating tables (and splitting a
 * 1 GiB page) as needed; 0 when out of table space */
static uint64_t *pde_for(uint64_t *pml4, uint64_t p)
{
    uint64_t *e4 = &pml4[(p >> 39) & 511];
    if (!(*e4 & 1)) {
        uint64_t *t = new_table();
        if (!t)
            return 0;
        *e4 = (uint64_t)(uintptr_t)t | 0x3;
    }
    uint64_t *pdpt = (uint64_t *)(*e4 & 0x000FFFFFFFFFF000ull);
    uint64_t *e3 = &pdpt[(p >> 30) & 511];
    if (*e3 & 1 && (*e3 & PTE_PS)) {
        if (g_nsplit == 8)
            return 0;
        uint64_t *pd = g_split_pd[g_nsplit++];
        uint64_t base = *e3 & ~0x3FFFFFFFull & 0x000FFFFFFFFFFFFFull, flags = *e3 & 0x1F;
        for (int i = 0; i < 512; i++)
            pd[i] = (base + ((uint64_t)i << 21)) | flags | PTE_PS;
        *e3 = (uint64_t)(uintptr_t)pd | 0x3;
    } else if (!(*e3 & 1)) {
        uint64_t *t = new_table();
        if (!t)
            return 0;
        *e3 = (uint64_t)(uintptr_t)t | 0x3;
    }
    uint64_t *pd = (uint64_t *)(*e3 & 0x000FFFFFFFFFF000ull);
    uint64_t *e2 = &pd[(p >> 21) & 511];
    if (!(*e2 & 1))
        *e2 = (p & ~0x1FFFFFull) | PTE_PS | 0x3;    /* new identity mapping */
    return e2;
}

int page_set_type(uint64_t phys, uint64_t len, int type)
{
    if (!len || phys + len > (1ull << 47))
        return -1;
    if (type == MEM_WC) {
        pat_enable_wc();
        if (!g_pat_wc)
            type = MEM_UC;
    }
    uint64_t cr3;
    __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
    uint64_t *pml4 = (uint64_t *)(cr3 & ~0xFFFull);
    for (uint64_t p = phys & ~0x1FFFFFull; p < phys + len; p += 0x200000) {
        uint64_t *pde = pde_for(pml4, p);
        if (!pde)
            return -1;
        uint64_t v = *pde & ~(PTE_PWT | PTE_PCD | PDE_PAT);
        if (type == MEM_UC)
            v |= PTE_PWT | PTE_PCD;
        else if (type == MEM_WC)
            v |= PDE_PAT;
        *pde = v;
    }
    __asm__ volatile("mov %0, %%cr3" : : "r"(cr3) : "memory");
    return 0;
}
