/* arch/x86_64/smp.c - wake application processors with INIT-SIPI-SIPI and
 * run data-parallel work (matrix-vector rows) on every core.
 *
 * Work distribution: the BSP publishes a job and bumps a generation counter;
 * every CPU (BSP included) grabs row chunks with an atomic fetch-add until
 * the range is exhausted, then the BSP waits for all APs to check out.
 * No interrupts are needed: APs spin with `pause` between jobs.
 */
#include "smp.h"
#include "cpu.h"
#include "../../kernel/lib.h"
#include "../../kernel/mem.h"

#define TRAMP_ADDR 0x8000
#define AP_STACK_SIZE (128 * 1024)
#define MAX_CPUS 64

extern const uint8_t smp_tramp_start[], smp_tramp_end[];
extern uint64_t smp_tramp_cr3, smp_tramp_stacks, smp_tramp_stack_size, smp_tramp_entry;
extern uint32_t smp_tramp_counter, smp_tramp_max_aps;
extern uint64_t boot_mapped_bytes;

static volatile uint32_t *g_lapic;
uint64_t g_lapic_eoi;                   /* used by isr_ipi_wake */
static volatile int g_sleepers;         /* APs currently halted */
static uint64_t g_spin_cycles;
void isr_ipi_wake(void);
void isr_spurious(void);
#define WAKE_VECTOR 0xF0
static int g_ncpus = 1;
static volatile int g_aps_online;
static volatile int g_smp_ready;        /* g_ncpus is final */

/* job state */
static volatile uint64_t g_job_gen;
static par_fn_t volatile g_job_fn;
static void *volatile g_job_ctx;
static volatile int64_t g_job_n, g_job_chunk;
static volatile int64_t g_job_next;
static volatile int g_job_done;

static void lapic_write(uint32_t reg, uint32_t v) { g_lapic[reg / 4] = v; }
static uint32_t lapic_read(uint32_t reg) { return g_lapic[reg / 4]; }

static void delay_us(uint64_t us)
{
    uint64_t end = rdtsc() + g_tsc_hz / 1000000 * us;
    while (rdtsc() < end)
        cpu_relax();
}

static void run_chunks(void)
{
    par_fn_t fn = g_job_fn;
    void *ctx = g_job_ctx;
    int64_t n = g_job_n, chunk = g_job_chunk;
    for (;;) {
        int64_t s = __atomic_fetch_add(&g_job_next, chunk, __ATOMIC_RELAXED);
        if (s >= n)
            break;
        fn(ctx, s, s + chunk < n ? s + chunk : n);
    }
}

void ap_main(int idx);
void ap_main(int idx)
{
    extern void idt_load_ap(void);
    idt_load_ap();
    /* enable this AP's LAPIC so it can receive the wake-up IPI */
    lapic_write(0xF0, lapic_read(0xF0) | 0x1FF);
    __atomic_fetch_add(&g_aps_online, 1, __ATOMIC_RELEASE);
    /* APs beyond the smp= limit (or that checked in after the BSP stopped
     * counting) must not take part in jobs: parallel_for waits for exactly
     * g_ncpus - 1 check-outs, so an extra worker could let it return while a
     * counted AP is still writing results, and its late check-out would
     * corrupt the next job's count. */
    while (!__atomic_load_n(&g_smp_ready, __ATOMIC_ACQUIRE))
        cpu_relax();
    if (idx >= g_ncpus - 1)
        for (;;)
            __asm__ volatile("cli; hlt");
    uint64_t seen = 0;
    for (;;) {
        /* spin briefly (back-to-back matvecs during generation), then halt */
        uint64_t until = rdtsc() + g_spin_cycles;
        while (__atomic_load_n(&g_job_gen, __ATOMIC_ACQUIRE) == seen && rdtsc() < until)
            cpu_relax();
        if (__atomic_load_n(&g_job_gen, __ATOMIC_ACQUIRE) == seen) {
            __asm__ volatile("cli");
            __atomic_fetch_add(&g_sleepers, 1, __ATOMIC_SEQ_CST);
            if (__atomic_load_n(&g_job_gen, __ATOMIC_SEQ_CST) == seen)
                __asm__ volatile("sti; hlt" ::: "memory");  /* sti shadow: no lost wake-up */
            __asm__ volatile("cli");
            __atomic_fetch_sub(&g_sleepers, 1, __ATOMIC_SEQ_CST);
            continue;
        }
        seen = __atomic_load_n(&g_job_gen, __ATOMIC_ACQUIRE);
        run_chunks();
        __atomic_fetch_add(&g_job_done, 1, __ATOMIC_RELEASE);
    }
}

static void wake_aps(void)
{
    if (__atomic_load_n(&g_sleepers, __ATOMIC_SEQ_CST) == 0)
        return;
    while (lapic_read(0x300) & (1u << 12))     /* previous IPI still pending */
        cpu_relax();
    lapic_write(0x310, 0);
    lapic_write(0x300, 0x000C4000 | WAKE_VECTOR);   /* fixed, all excluding self */
}

void smp_parallel_for(int64_t n, int64_t chunk, par_fn_t fn, void *ctx)
{
    if (n <= 0)
        return;
    if (chunk < 1)
        chunk = 1;
    int aps = g_ncpus - 1;
    if (aps == 0 || n <= chunk) {
        fn(ctx, 0, n);
        return;
    }
    g_job_fn = fn;
    g_job_ctx = ctx;
    g_job_n = n;
    g_job_chunk = chunk;
    __atomic_store_n(&g_job_next, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_job_done, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_job_gen, 1, __ATOMIC_SEQ_CST);
    wake_aps();
    run_chunks();
    while (__atomic_load_n(&g_job_done, __ATOMIC_ACQUIRE) < aps)
        cpu_relax();
}

int smp_ncpus(void) { return g_ncpus; }

/* mark the 2 MiB / 1 GiB page holding the LAPIC as uncacheable */
static void map_uncached(uint64_t phys)
{
    uint64_t cr3;
    __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
    uint64_t *pml4 = (uint64_t *)(cr3 & ~0xFFFull);
    uint64_t *pdpt = (uint64_t *)(pml4[0] & ~0xFFFull);
    uint64_t *e = &pdpt[phys >> 30];
    if (!(*e & 0x80)) {     /* not a 1 GiB page: walk to the 2 MiB entry */
        uint64_t *pd = (uint64_t *)(*e & ~0xFFFull);
        e = &pd[(phys >> 21) & 511];
    }
    *e |= (1u << 4) | (1u << 3);    /* PCD | PWT */
    __asm__ volatile("mov %0, %%cr3" : : "r"(cr3) : "memory");
}

int smp_init(int max_cpus)
{
    uint32_t a, b, c, d;
    cpuid(1, 0, &a, &b, &c, &d);
    if (!(d & (1u << 9)) || max_cpus <= 1)
        return g_ncpus = 1;
    uint32_t lo, hi;
    __asm__ volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(0x1B));
    uint64_t base = (((uint64_t)hi << 32) | lo) & 0xFFFFFF000ull;
    if (!base || base >= boot_mapped_bytes)
        return g_ncpus = 1;
    if (max_cpus > MAX_CPUS)
        max_cpus = MAX_CPUS;
    map_uncached(base);
    g_lapic = (volatile uint32_t *)base;
    g_lapic_eoi = base + 0xB0;
    g_spin_cycles = g_tsc_hz / 5000;            /* ~200 us */
    idt_set_gate(WAKE_VECTOR, isr_ipi_wake);
    idt_set_gate(0xFF, isr_spurious);
    /* enable the BSP's LAPIC (spurious vector 0xFF) */
    __asm__ volatile("wrmsr" : : "c"(0x1B), "a"(lo | (1u << 11)), "d"(hi));
    lapic_write(0xF0, lapic_read(0xF0) | 0x1FF);

    /* trampoline parameters */
    uint64_t cr3;
    __asm__ volatile("mov %%cr3, %0" : "=r"(cr3));
    uint8_t *stacks = bump_alloc_raw((size_t)MAX_CPUS * AP_STACK_SIZE, 4096);
    size_t tsz = (size_t)(smp_tramp_end - smp_tramp_start);
    memcpy((void *)TRAMP_ADDR, smp_tramp_start, tsz);
#define TP(sym) (*(volatile uint64_t *)(TRAMP_ADDR + ((const uint8_t *)&(sym) - smp_tramp_start)))
    TP(smp_tramp_cr3) = cr3;
    TP(smp_tramp_stacks) = (uint64_t)stacks;
    TP(smp_tramp_stack_size) = AP_STACK_SIZE;
    TP(smp_tramp_entry) = (uint64_t)ap_main;
    *(volatile uint32_t *)(TRAMP_ADDR + ((const uint8_t *)&smp_tramp_counter - smp_tramp_start)) = 0;
    *(volatile uint32_t *)(TRAMP_ADDR + ((const uint8_t *)&smp_tramp_max_aps - smp_tramp_start)) =
        MAX_CPUS - 1;   /* stack slot i + 1 is the top of AP i's stack */
#undef TP

    /* INIT, then two STARTUP IPIs to all-excluding-self */
    lapic_write(0x310, 0);
    lapic_write(0x300, 0x000C4500);
    delay_us(10000);
    for (int i = 0; i < 2; i++) {
        lapic_write(0x310, 0);
        lapic_write(0x300, 0x000C4600 | (TRAMP_ADDR >> 12));
        delay_us(200);
    }
    /* wait for APs to check in (up to 200 ms, stop early once stable) */
    int last = -1;
    uint64_t stable_since = rdtsc();
    uint64_t end = rdtsc() + g_tsc_hz / 5;
    while (rdtsc() < end) {
        int n = __atomic_load_n(&g_aps_online, __ATOMIC_ACQUIRE);
        if (n != last) {
            last = n;
            stable_since = rdtsc();
        } else if (n > 0 && rdtsc() - stable_since > g_tsc_hz / 50) {
            break;
        }
        cpu_relax();
    }
    int aps = __atomic_load_n(&g_aps_online, __ATOMIC_ACQUIRE);
    if (aps > max_cpus - 1)
        aps = max_cpus - 1;     /* surplus APs just idle in their spin loop */
    g_ncpus = 1 + aps;
    __atomic_store_n(&g_smp_ready, 1, __ATOMIC_RELEASE);
    return g_ncpus;
}
