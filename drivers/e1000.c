/* drivers/e1000.c - Intel 8254x / 82574 gigabit NIC with legacy descriptors,
 * polled (no interrupts).  The kernel identity-maps all RAM, so descriptor and
 * buffer virtual addresses are their DMA (physical) addresses. */
#include "nic.h"
#include "pci.h"
#include "../kernel/lib.h"
#include "../arch/x86_64/cpu.h"
#include "../arch/x86_64/paging.h"

#define REG_CTRL 0x0000
#define REG_STATUS 0x0008
#define REG_ICR 0x00C0
#define REG_IMC 0x00D8
#define REG_RCTL 0x0100
#define REG_TCTL 0x0400
#define REG_TIPG 0x0410
#define REG_RDBAL 0x2800
#define REG_RDBAH 0x2804
#define REG_RDLEN 0x2808
#define REG_RDH 0x2810
#define REG_RDT 0x2818
#define REG_TDBAL 0x3800
#define REG_TDBAH 0x3804
#define REG_TDLEN 0x3808
#define REG_TDH 0x3810
#define REG_TDT 0x3818
#define REG_MTA 0x5200
#define REG_RAL0 0x5400
#define REG_RAH0 0x5404

#define CTRL_SLU (1u << 6)
#define CTRL_RST (1u << 26)
#define RCTL_EN (1u << 1)
#define RCTL_BAM (1u << 15)
#define RCTL_SECRC (1u << 26)
#define TCTL_EN (1u << 1)
#define TCTL_PSP (1u << 3)

#define NRX 64
#define NTX 32
#define BUFSZ 2048

typedef struct {
    uint64_t addr;
    uint16_t len, csum;
    uint8_t status, errors;
    uint16_t special;
} __attribute__((packed)) rx_desc_t;

typedef struct {
    uint64_t addr;
    uint16_t len;
    uint8_t cso, cmd, status, css;
    uint16_t special;
} __attribute__((packed)) tx_desc_t;

static volatile uint8_t *g_mmio;
static rx_desc_t g_rx[NRX] __attribute__((aligned(128)));
static tx_desc_t g_tx[NTX] __attribute__((aligned(128)));
static uint8_t g_rxbuf[NRX][BUFSZ] __attribute__((aligned(16)));
static uint8_t g_txbuf[NTX][BUFSZ] __attribute__((aligned(16)));
static unsigned g_rx_cur, g_tx_cur;

static inline uint32_t rd(uint32_t r) { __asm__ volatile("" ::: "memory"); return *(volatile uint32_t *)(g_mmio + r); }
static inline void wr(uint32_t r, uint32_t v) { __asm__ volatile("" ::: "memory"); *(volatile uint32_t *)(g_mmio + r) = v; }

static void delay_us(uint64_t us)
{
    uint64_t end = rdtsc() + g_tsc_hz / 1000000 * us;
    while (rdtsc() < end)
        cpu_relax();
}

static int e1000_init(uint8_t mac[6], char *desc, size_t desc_cap)
{
    static const uint16_t ids[] = {
        0x100E,   /* 82540EM (QEMU default "e1000") */
        0x100F,   /* 82545EM copper */
        0x1004,   /* 82543GC */
        0x1026,   /* 82545GM */
        0x10D3,   /* 82574L ("e1000e") */
        0x107C,   /* 82541PI */
        0x105E,   /* 82571EB */
        0x107D,   /* 82572EI copper */
        0x10B9,   /* 82572EI */
        0x108C,   /* 82573E */
        0x109A,   /* 82573L */
        0x150C,   /* 82583V */
        0,
    };
    pci_dev_t d;
    if (!pci_find(0x8086, ids, &d))
        return -1;
    uint64_t base = pci_bar_mem(&d, 0);
    if (!base)
        return -1;
    pci_enable(&d);
    /* memory space + bus mastering, legacy INTx disabled (we poll) */
    pci_write32(&d, 0x04, (pci_read32(&d, 0x04) & 0xFFFF0000u) | 0x0406);
    if (page_set_type(base, 0x20000, MEM_UC))
        return -1;
    g_mmio = (volatile uint8_t *)(uintptr_t)base;

    wr(REG_IMC, 0xFFFFFFFF);
    wr(REG_CTRL, rd(REG_CTRL) | CTRL_RST);
    delay_us(10000);
    for (int i = 0; i < 1000 && (rd(REG_CTRL) & CTRL_RST); i++)
        delay_us(100);
    wr(REG_IMC, 0xFFFFFFFF);
    (void)rd(REG_ICR);
    wr(REG_CTRL, (rd(REG_CTRL) | CTRL_SLU) & ~(1u << 3) /* LRST */ & ~(1u << 31) /* PHY_RST */);

    /* MAC address: the receive-address registers are loaded from the EEPROM */
    uint32_t ral = rd(REG_RAL0), rah = rd(REG_RAH0);
    for (int i = 0; i < 4; i++)
        mac[i] = (uint8_t)(ral >> (8 * i));
    mac[4] = (uint8_t)rah;
    mac[5] = (uint8_t)(rah >> 8);
    wr(REG_RAH0, rah | (1u << 31));   /* address valid */
    for (int i = 0; i < 128; i++)
        wr(REG_MTA + 4 * i, 0);

    for (int i = 0; i < NRX; i++) {
        memset(&g_rx[i], 0, sizeof(g_rx[i]));
        g_rx[i].addr = (uint64_t)(uintptr_t)g_rxbuf[i];
    }
    wr(REG_RDBAL, (uint32_t)(uintptr_t)g_rx);
    wr(REG_RDBAH, (uint32_t)((uint64_t)(uintptr_t)g_rx >> 32));
    wr(REG_RDLEN, sizeof(g_rx));
    wr(REG_RDH, 0);
    wr(REG_RDT, NRX - 1);
    g_rx_cur = 0;
    wr(REG_RCTL, RCTL_EN | RCTL_BAM | RCTL_SECRC);    /* 2048-byte buffers */

    for (int i = 0; i < NTX; i++) {
        memset(&g_tx[i], 0, sizeof(g_tx[i]));
        g_tx[i].addr = (uint64_t)(uintptr_t)g_txbuf[i];
        g_tx[i].status = 1;     /* DD: free */
    }
    wr(REG_TDBAL, (uint32_t)(uintptr_t)g_tx);
    wr(REG_TDBAH, (uint32_t)((uint64_t)(uintptr_t)g_tx >> 32));
    wr(REG_TDLEN, sizeof(g_tx));
    wr(REG_TDH, 0);
    wr(REG_TDT, 0);
    g_tx_cur = 0;
    wr(REG_TCTL, TCTL_EN | TCTL_PSP | (0x10u << 4) | (0x40u << 12));
    wr(REG_TIPG, 0x0060200A);

    k_snprintf(desc, desc_cap, "Intel %04x at %02x:%02x.%d, MMIO %lx", d.device, d.bus, d.dev, d.fn,
               base);
    return 0;
}

static int e1000_link_up(void) { return g_mmio && (rd(REG_STATUS) & 2); }

static int e1000_send(const void *frame, size_t len)
{
    if (!g_mmio || len > BUFSZ)
        return -1;
    tx_desc_t *t = &g_tx[g_tx_cur];
    for (int spin = 0; !(*(volatile uint8_t *)&t->status & 1); spin++) {
        if (spin > 100000) {
            g_nic_stats.tx_busy++;
            return -1;
        }
        cpu_relax();
    }
    memcpy(g_txbuf[g_tx_cur], frame, len);
    if (len < 60) {
        memset(g_txbuf[g_tx_cur] + len, 0, 60 - len);
        len = 60;
    }
    t->len = (uint16_t)len;
    t->cso = 0;
    t->css = 0;
    t->special = 0;
    t->status = 0;
    t->cmd = 0x01 | 0x02 | 0x08;    /* EOP | IFCS | RS */
    __asm__ volatile("sfence" ::: "memory");
    g_tx_cur = (g_tx_cur + 1) % NTX;
    wr(REG_TDT, g_tx_cur);
    return 0;
}

static size_t e1000_recv(void *buf, size_t cap)
{
    if (!g_mmio)
        return 0;
    for (;;) {
        rx_desc_t *r = &g_rx[g_rx_cur];
        if (!(*(volatile uint8_t *)&r->status & 1))
            return 0;
        __asm__ volatile("lfence" ::: "memory");
        size_t len = r->len;
        int ok = (r->status & 2) && !r->errors && len <= cap;   /* EOP, no errors */
        if (ok)
            memcpy(buf, g_rxbuf[g_rx_cur], len);
        else
            g_nic_stats.rx_dropped++;
        r->status = 0;
        unsigned done = g_rx_cur;
        g_rx_cur = (g_rx_cur + 1) % NRX;
        __asm__ volatile("sfence" ::: "memory");
        wr(REG_RDT, done);
        if (ok)
            return len;
    }
}

const nic_driver_t nic_e1000 = { "e1000", e1000_init, e1000_link_up, e1000_send, e1000_recv, 0 };
