/* kernel/mem.c - physical memory ranges + deterministic bump allocator
 *
 * The boot memory map is turned into a sorted list of free, identity-mapped
 * ranges (minus kernel image, boot modules and the multiboot info).  The bump
 * allocator walks those ranges in ascending order; each allocation is aligned
 * and zero-filled (bump_alloc_raw skips the fill for buffers that are fully
 * written before they are read).  bump_mark()/bump_release() let /clear rewind it.
 */
#include "mem.h"
#include "lib.h"

typedef struct {
    uint64_t base, end;     /* [base, end) */
} range_t;

static range_t g_free[MEM_MAX_RANGES];
static int g_nfree;
static range_t g_resv[MEM_MAX_RANGES];
static int g_nresv;

static int g_cur;           /* current range index */
static uint64_t g_off;      /* current address inside g_free[g_cur] */
static uint64_t g_used;

void mem_add_free(uint64_t base, uint64_t len)
{
    if (g_nfree < MEM_MAX_RANGES && len)
        g_free[g_nfree++] = (range_t){ base, base + len };
}

void mem_reserve(uint64_t base, uint64_t len)
{
    if (g_nresv < MEM_MAX_RANGES && len)
        g_resv[g_nresv++] = (range_t){ base, base + len };
}

static void sort_ranges(range_t *r, int n)
{
    for (int i = 1; i < n; i++) {
        range_t k = r[i];
        int j = i - 1;
        while (j >= 0 && r[j].base > k.base) {
            r[j + 1] = r[j];
            j--;
        }
        r[j + 1] = k;
    }
}

void mem_finalize(uint64_t mapped_limit)
{
    range_t out[MEM_MAX_RANGES];
    int nout = 0;

    /* never hand out the first MiB (BIOS, VGA, real-mode structures) */
    mem_reserve(0, 0x100000);

    for (int i = 0; i < g_nfree; i++) {
        /* subtract reserved ranges; split into at most MEM_MAX_RANGES pieces */
        range_t pieces[MEM_MAX_RANGES];
        int np = 0;
        pieces[np++] = g_free[i];
        for (int r = 0; r < g_nresv; r++) {
            range_t rv = g_resv[r];
            int nnp = 0;
            range_t tmp[MEM_MAX_RANGES];
            for (int p = 0; p < np; p++) {
                range_t pc = pieces[p];
                if (rv.end <= pc.base || rv.base >= pc.end) {
                    tmp[nnp++] = pc;
                    continue;
                }
                if (rv.base > pc.base && nnp < MEM_MAX_RANGES)
                    tmp[nnp++] = (range_t){ pc.base, rv.base };
                if (rv.end < pc.end && nnp < MEM_MAX_RANGES)
                    tmp[nnp++] = (range_t){ rv.end, pc.end };
            }
            memcpy(pieces, tmp, sizeof(range_t) * (size_t)nnp);
            np = nnp;
        }
        for (int p = 0; p < np && nout < MEM_MAX_RANGES; p++) {
            range_t pc = pieces[p];
            pc.base = ALIGN_UP(pc.base, 4096);
            pc.end &= ~0xFFFull;
            if (pc.end > mapped_limit)
                pc.end = mapped_limit;
            if (pc.end > pc.base + 4096)
                out[nout++] = pc;
        }
    }
    sort_ranges(out, nout);
    memcpy(g_free, out, sizeof(range_t) * (size_t)nout);
    g_nfree = nout;
    g_cur = 0;
    g_off = nout ? g_free[0].base : 0;
    g_used = 0;
}

static void *bump_take(size_t size, size_t align)
{
    if (align < 64)
        align = 64;
    size = ALIGN_UP(size, 64);
    for (int r = g_cur; r < g_nfree; r++) {
        uint64_t start = (r == g_cur) ? g_off : g_free[r].base;
        uint64_t a = ALIGN_UP(start, align);
        if (a + size <= g_free[r].end) {
            g_cur = r;
            g_off = a + size;
            g_used += size;
            return (void *)a;
        }
    }
    kprintf("\n[mem] FATAL: out of memory allocating %lu bytes\n", (uint64_t)size);
    for (;;)
        __asm__ volatile("cli; hlt");
}

void *bump_alloc(size_t size, size_t align)
{
    void *p = bump_take(size, align);
    memset(p, 0, ALIGN_UP(size, 64));
    return p;
}

void *bump_alloc_raw(size_t size, size_t align) { return bump_take(size, align); }

bump_mark_t bump_mark(void) { return (bump_mark_t){ g_cur, g_off }; }

void bump_release(bump_mark_t m)
{
    g_cur = m.range;
    g_off = m.off;
}

uint64_t mem_total_free(void)
{
    uint64_t t = 0;
    for (int i = 0; i < g_nfree; i++)
        t += g_free[i].end - g_free[i].base;
    return t;
}

uint64_t mem_used(void)
{
    uint64_t t = 0;
    for (int i = 0; i < g_cur && i < g_nfree; i++)
        t += g_free[i].end - g_free[i].base;
    if (g_cur < g_nfree)
        t += g_off - g_free[g_cur].base;
    return t;
}

void mem_dump(void)
{
    for (int i = 0; i < g_nfree; i++)
        kprintf("  ram  %p - %p  (%lu MiB)\n", (void *)g_free[i].base,
                (void *)g_free[i].end, (g_free[i].end - g_free[i].base) >> 20);
}
