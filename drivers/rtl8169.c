/* drivers/rtl8169.c - Realtek RTL8169 / RTL8111 / RTL8168 / RTL8101 / RTL8136
 * ("r8169" family) gigabit and fast Ethernet, descriptor-ring datapath,
 * polled. The bring-up is the minimal one iPXE's realtek driver uses on these
 * chips (reset, C+ mode, rings, receive config, PHY autoneg restart); the
 * per-chip PHY tuning tables Linux applies are not needed for a working link.
 */
#include "nic.h"
#include "pci.h"
#include "../kernel/lib.h"
#include "../arch/x86_64/cpu.h"
#include "../arch/x86_64/paging.h"

#define R_IDR0     0x00
#define R_MAR0     0x08
#define R_MAR4     0x0C
#define R_TNPDS    0x20     /* TX normal-priority ring (64-bit) */
#define R_CR       0x37
#define R_TPPOLL   0x38
#define R_IMR      0x3C
#define R_ISR      0x3E
#define R_TCR      0x40
#define R_RCR      0x44
#define R_PHYAR    0x60
#define R_PHYSTAT  0x6C
#define R_RMS      0xDA
#define R_CPCR     0xE0
#define R_RDSAR    0xE4     /* RX ring (64-bit) */
#define R_MISC     0xF0

#define CR_RST     0x10
#define CR_RE      0x08
#define CR_TE      0x04
#define TPPOLL_NPQ 0x40
#define PHYAR_FLAG 0x80000000u
#define PHYSTAT_LINK 0x02
#define PHYSTAT_1000 0x10
#define PHYSTAT_100  0x08
#define PHYSTAT_FULL 0x01

#define DESC_OWN   0x8000
#define DESC_EOR   0x4000
#define DESC_FS    0x2000
#define DESC_LS    0x1000
#define DESC_RES   0x0020   /* RX error summary */

#define NTX 64
#define NRX 64
#define BUFSZ 2048
#define RX_MAX 1526         /* 1514 + VLAN + CRC + slack */

typedef struct {
    uint16_t len, flags;
    uint32_t reserved;
    uint64_t addr;
} __attribute__((packed)) desc_t;

static desc_t g_txd[NTX] __attribute__((aligned(256)));
static desc_t g_rxd[NRX] __attribute__((aligned(256)));
static uint8_t g_rxbuf[NRX][BUFSZ] __attribute__((aligned(4096)));
static uint8_t g_txbuf[NTX][BUFSZ] __attribute__((aligned(4096)));
static volatile uint8_t *g_mmio;
static unsigned g_tx_prod, g_tx_cons, g_rx_cur;
static pci_dev_t g_pci;

static inline uint8_t rd8(uint32_t r) { __asm__ volatile("" ::: "memory"); return *(volatile uint8_t *)(g_mmio + r); }
static inline uint16_t rd16(uint32_t r) { __asm__ volatile("" ::: "memory"); return *(volatile uint16_t *)(g_mmio + r); }
static inline uint32_t rd32(uint32_t r) { __asm__ volatile("" ::: "memory"); return *(volatile uint32_t *)(g_mmio + r); }
static inline void wr8(uint32_t r, uint8_t v) { __asm__ volatile("" ::: "memory"); *(volatile uint8_t *)(g_mmio + r) = v; }
static inline void wr16(uint32_t r, uint16_t v) { __asm__ volatile("" ::: "memory"); *(volatile uint16_t *)(g_mmio + r) = v; }
static inline void wr32(uint32_t r, uint32_t v) { __asm__ volatile("" ::: "memory"); *(volatile uint32_t *)(g_mmio + r) = v; }

static void udelay(uint64_t us)
{
    uint64_t end = rdtsc() + g_tsc_hz / 1000000 * us;
    while (rdtsc() < end)
        cpu_relax();
}

static int mii_read(int reg)
{
    wr32(R_PHYAR, (uint32_t)reg << 16);
    for (int i = 0; i < 2000; i++) {
        uint32_t v = rd32(R_PHYAR);
        if (v & PHYAR_FLAG)
            return (int)(v & 0xFFFF);
        udelay(1);
    }
    return -1;
}

static int mii_write(int reg, uint16_t v)
{
    wr32(R_PHYAR, PHYAR_FLAG | (uint32_t)reg << 16 | v);
    for (int i = 0; i < 2000; i++) {
        if (!(rd32(R_PHYAR) & PHYAR_FLAG))
            return 0;
        udelay(1);
    }
    return -1;
}

static int chip_reset(void)
{
    wr8(R_CR, CR_RST);
    for (int i = 0; i < 100; i++) {
        if (!(rd8(R_CR) & CR_RST)) {
            wr32(R_MISC, rd32(R_MISC) & ~0x00080000u);     /* RXDV_DIS off */
            return 0;
        }
        udelay(1000);
    }
    return -1;
}

static void phy_restart(void)
{
    /* reset the PHY, advertise 1000BASE-T too, restart autonegotiation */
    mii_write(0x00, 0x8000);
    for (int i = 0; i < 500; i++) {
        int b = mii_read(0x00);
        if (b >= 0 && !(b & 0x8000))
            break;
        udelay(1000);
    }
    int c1000 = mii_read(0x09);
    if (c1000 >= 0)
        mii_write(0x09, (uint16_t)(c1000 | 0x0300));
    mii_write(0x0E, 0);         /* MMD access data: clear (iPXE does the same) */
    int bmcr = mii_read(0x00);
    if (bmcr >= 0)
        mii_write(0x00, (uint16_t)(bmcr | 0x1000 | 0x0200));
}

static void rx_arm(unsigned i)
{
    g_rxd[i].addr = (uint64_t)(uintptr_t)g_rxbuf[i];
    g_rxd[i].len = RX_MAX;
    __asm__ volatile("sfence" ::: "memory");
    g_rxd[i].flags = (uint16_t)(DESC_OWN | (i == NRX - 1 ? DESC_EOR : 0));
}

static int rtl_init(uint8_t mac[6], char *desc, size_t cap)
{
    static const uint16_t ids[] = { 0x8161, 0x8167, 0x8168, 0x8169, 0x8136, 0x2502, 0x2600, 0 };
    if (!pci_find(0x10EC, ids, &g_pci))
        return -1;
    /* the MMIO window is BAR2 on PCIe parts (BAR0 is I/O), BAR1 on the 8169 */
    uint64_t base = 0;
    for (int i = 0; i < 6 && !base; i++)
        if (!(g_pci.bar[i] & 1) && g_pci.bar[i])
            base = pci_bar_mem(&g_pci, i);
    if (!base || page_set_type(base, 0x1000, MEM_UC))
        return -1;
    pci_enable(&g_pci);
    g_mmio = (volatile uint8_t *)(uintptr_t)base;
    if (chip_reset()) {
        g_mmio = 0;
        return -1;
    }
    wr16(R_IMR, 0);
    wr16(R_ISR, 0xFFFF);
    /* C+ mode: descriptor datapath, 64-bit DMA, no VLAN stripping */
    wr16(R_RMS, RX_MAX);
    uint16_t cp = rd16(R_CPCR);
    cp = (uint16_t)((cp | 0x0008 | 0x0002 | 0x0001 | 0x0010) & ~0x0040);
    wr16(R_CPCR, cp);
    if (rd16(R_RMS) != RX_MAX) {    /* an RTL8139 (no descriptor rings): not ours */
        g_mmio = 0;
        return -1;
    }
    for (int i = 0; i < 6; i++)
        mac[i] = rd8(R_IDR0 + (uint32_t)i);
    phy_restart();

    memset(g_txd, 0, sizeof(g_txd));
    memset(g_rxd, 0, sizeof(g_rxd));
    for (unsigned i = 0; i < NRX; i++)
        rx_arm(i);
    g_tx_prod = g_tx_cons = g_rx_cur = 0;
    uint64_t t = (uint64_t)(uintptr_t)g_txd, r = (uint64_t)(uintptr_t)g_rxd;
    wr32(R_TNPDS + 4, (uint32_t)(t >> 32));
    wr32(R_TNPDS, (uint32_t)t);
    wr32(R_RDSAR + 4, (uint32_t)(r >> 32));
    wr32(R_RDSAR, (uint32_t)r);
    wr32(R_MAR0, 0xFFFFFFFF);
    wr32(R_MAR4, 0xFFFFFFFF);
    wr8(R_CR, CR_TE | CR_RE);
    wr32(R_TCR, (rd32(R_TCR) & ~(7u << 8)) | (7u << 8));        /* unlimited DMA burst */
    uint32_t rcr = rd32(R_RCR);
    rcr &= ~(0x01000000u | (7u << 13) | (3u << 11) | (7u << 8));
    rcr |= (7u << 13) | (7u << 8) | 0x80 | 0x08 | 0x04 | 0x02;  /* whole-packet FIFO, burst, AB AM APM */
    wr32(R_RCR, rcr);
    k_snprintf(desc, cap, "Realtek %04x at %02x:%02x.%d", g_pci.device, g_pci.bus, g_pci.dev, g_pci.fn);
    return 0;
}

static int rtl_link_up(void) { return g_mmio && (rd8(R_PHYSTAT) & PHYSTAT_LINK); }

static int rtl_send(const void *frame, size_t len)
{
    if (!g_mmio || len > BUFSZ)
        return -1;
    /* reclaim finished descriptors */
    while (g_tx_cons != g_tx_prod && !(*(volatile uint16_t *)&g_txd[g_tx_cons % NTX].flags & DESC_OWN))
        g_tx_cons++;
    for (int spin = 0; g_tx_prod - g_tx_cons >= NTX; spin++) {
        if (spin > 20000) {
            g_nic_stats.tx_busy++;
            return -1;
        }
        udelay(1);
        while (g_tx_cons != g_tx_prod &&
               !(*(volatile uint16_t *)&g_txd[g_tx_cons % NTX].flags & DESC_OWN))
            g_tx_cons++;
    }
    unsigned i = g_tx_prod % NTX;
    memcpy(g_txbuf[i], frame, len);
    if (len < 60) {
        memset(g_txbuf[i] + len, 0, 60 - len);
        len = 60;
    }
    g_txd[i].addr = (uint64_t)(uintptr_t)g_txbuf[i];
    g_txd[i].len = (uint16_t)len;
    __asm__ volatile("sfence" ::: "memory");
    g_txd[i].flags = (uint16_t)(DESC_OWN | DESC_FS | DESC_LS | (i == NTX - 1 ? DESC_EOR : 0));
    __asm__ volatile("sfence" ::: "memory");
    g_tx_prod++;
    wr8(R_TPPOLL, TPPOLL_NPQ);
    return 0;
}

static size_t rtl_recv(void *buf, size_t cap)
{
    if (!g_mmio)
        return 0;
    uint16_t isr = rd16(R_ISR);
    if (isr)
        wr16(R_ISR, isr);       /* ack: some chips stall RX on unacked overflow */
    for (;;) {
        desc_t *d = &g_rxd[g_rx_cur];
        uint16_t fl = *(volatile uint16_t *)&d->flags;
        if (fl & DESC_OWN)
            return 0;
        __asm__ volatile("lfence" ::: "memory");
        size_t len = d->len & 0x3FFF;
        len = len >= 4 ? len - 4 : 0;          /* strip CRC */
        int ok = !(fl & DESC_RES) && (fl & DESC_FS) && (fl & DESC_LS) && len && len <= cap;
        if (ok)
            memcpy(buf, g_rxbuf[g_rx_cur], len);
        else
            g_nic_stats.rx_dropped++;
        rx_arm(g_rx_cur);
        g_rx_cur = (g_rx_cur + 1) % NRX;
        if (ok)
            return len;
    }
}

const nic_driver_t nic_rtl8169 = { "r8169", rtl_init, rtl_link_up, rtl_send, rtl_recv, 0 };
