/* arch/x86_64/idt.c - IDT with exception handlers that print a crash report
 * (instead of silently triple-faulting) */
#include "cpu.h"
#include "../../kernel/lib.h"
#include "../../kernel/console.h"

typedef struct __attribute__((packed)) {
    uint16_t off_lo;
    uint16_t sel;
    uint8_t ist;
    uint8_t type;
    uint16_t off_mid;
    uint32_t off_hi;
    uint32_t zero;
} idt_entry_t;

typedef struct __attribute__((packed)) {
    uint16_t limit;
    uint64_t base;
} idt_ptr_t;

typedef struct {
    uint64_t r15, r14, r13, r12, r11, r10, r9, r8, rbp, rdi, rsi, rdx, rcx, rbx, rax;
    uint64_t vector, error;
    uint64_t rip, cs, rflags, rsp, ss;
} trap_frame_t;

extern const uint64_t isr_table[32];
static idt_entry_t g_idt[256] __attribute__((aligned(16)));
void idt_load_ap(void);

static const char *const g_exc_names[32] = {
    "#DE divide error", "#DB debug", "NMI", "#BP breakpoint", "#OF overflow",
    "#BR bound range", "#UD invalid opcode", "#NM device not available",
    "#DF double fault", "coproc overrun", "#TS invalid TSS", "#NP segment not present",
    "#SS stack fault", "#GP general protection", "#PF page fault", "reserved",
    "#MF x87 FP", "#AC alignment check", "#MC machine check", "#XM SIMD FP",
    "#VE virtualization", "#CP control protection", "reserved", "reserved",
    "reserved", "reserved", "reserved", "reserved", "reserved", "#VC", "#SX", "reserved",
};

void exception_dispatch(trap_frame_t *f)
{
    uint64_t cr2;
    __asm__ volatile("mov %%cr2, %0" : "=r"(cr2));
    con_set_color(COL_ERR);
    kprintf("\n\n*** CPU EXCEPTION %lu: %s  err=%lx\n", f->vector,
            f->vector < 32 ? g_exc_names[f->vector] : "?", f->error);
    kprintf("RIP=%p RSP=%p RFLAGS=%lx CR2=%p\n", (void *)f->rip, (void *)f->rsp, f->rflags, (void *)cr2);
    kprintf("RAX=%p RBX=%p RCX=%p RDX=%p\n", (void *)f->rax, (void *)f->rbx, (void *)f->rcx, (void *)f->rdx);
    kprintf("RSI=%p RDI=%p RBP=%p R8 =%p\n", (void *)f->rsi, (void *)f->rdi, (void *)f->rbp, (void *)f->r8);
    kprintf("system halted.\n");
    con_set_color(COL_TEXT);
    machine_halt(3);
}

void idt_init(void)
{
    for (int i = 0; i < 32; i++) {
        uint64_t h = isr_table[i];
        g_idt[i] = (idt_entry_t){
            .off_lo = (uint16_t)h,
            .sel = 0x08,
            .ist = 0,
            .type = 0x8E,
            .off_mid = (uint16_t)(h >> 16),
            .off_hi = (uint32_t)(h >> 32),
            .zero = 0,
        };
    }
    idt_load_ap();
}

void idt_set_gate(int vec, void (*handler)(void))
{
    uint64_t h = (uint64_t)handler;
    g_idt[vec] = (idt_entry_t){ (uint16_t)h, 0x08, 0, 0x8E, (uint16_t)(h >> 16),
                                (uint32_t)(h >> 32), 0 };
}

/* also used by application processors: same exception handlers */
void idt_load_ap(void)
{
    idt_ptr_t p = { sizeof(g_idt) - 1, (uint64_t)g_idt };
    __asm__ volatile("lidt %0" : : "m"(p));
}
