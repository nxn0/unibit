/* drivers/alx.c - Qualcomm Atheros AR8161/AR8162/AR8171/AR8172 and Killer
 * E2200/E2400/E2500 Ethernet ("alx"), polled.
 *
 * Register map and bring-up sequence follow the Linux alx driver
 * (drivers/net/ethernet/atheros/alx: reset_pcie -> reset_phy -> reset_mac ->
 * setup_speed_duplex -> configure -> rings; start_mac once the PHY reports a
 * link). Differences: no interrupts (IMR stays 0, we poll the RRD ring), no
 * offloads, no RSS, one TX queue, ASPM link power states left off.
 *
 * Rings: TPD (transmit packet descriptors, 16 B), RFD (receive free
 * descriptors: just a buffer address, 8 B) and RRD (receive return
 * descriptors written by the chip, 16 B). The chip has one register for the
 * upper 32 address bits of all rings, so they live together in .bss. */
#include "nic.h"
#include "pci.h"
#include "../kernel/lib.h"
#include "../arch/x86_64/cpu.h"
#include "../arch/x86_64/paging.h"

/* ---- registers (offsets in BAR0) ---- */
#define R_UE_SVRT        0x010C
#define R_EFLD           0x0204
#define R_SLD            0x0218
#define R_PDLL_TRNS1     0x1104
#define R_PMCTRL         0x12F8
#define R_MASTER         0x1400
#define R_IRQ_MODU_TIMER 0x1408
#define R_PHY_CTRL       0x140C
#define R_MAC_STS        0x1410
#define R_MDIO           0x1414
#define R_SERDES         0x1424
#define R_LPI_CTRL       0x1440
#define R_MDIO_EXTN      0x1448
#define R_IDLE_DECISN    0x1474
#define R_MAC_CTRL       0x1480
#define R_STAD0          0x1488
#define R_STAD1          0x148C
#define R_HASH_TBL0      0x1490
#define R_HASH_TBL1      0x1494
#define R_MTU            0x149C
#define R_WOL0           0x14A0
#define R_SRAM5          0x1524
#define R_SRAM9          0x1534
#define R_RX_BASE_HI     0x1540
#define R_TX_BASE_HI     0x1544
#define R_RFD_ADDR_LO    0x1550
#define R_RFD_RING_SZ    0x1560
#define R_RFD_BUF_SZ     0x1564
#define R_RRD_ADDR_LO    0x1568
#define R_RRD_RING_SZ    0x1578
#define R_TPD_PRI0_ADDR  0x1580
#define R_TPD_RING_SZ    0x1584
#define R_TXQ0           0x1590
#define R_TXQ1           0x1594
#define R_RXQ0           0x15A0
#define R_RXQ2           0x15A8
#define R_DMA            0x15C0
#define R_SMB_TIMER      0x15C4
#define R_TINT_TPD_THR   0x15C8
#define R_TINT_TIMER     0x15CC
#define R_RFD_PIDX       0x15E0
#define R_TPD_PRI0_PIDX  0x15F2
#define R_TPD_PRI0_CIDX  0x15F6
#define R_ISR            0x1600
#define R_IMR            0x1604
#define R_INT_RETRIG     0x1608
#define R_MSIX_MASK      0x0090
#define R_DRV            0x1804
#define R_CLK_GATE       0x1814
#define R_WRR            0x1938
#define R_HQTPD          0x193C
#define R_MISC           0x19C0
#define R_MISC2          0x19C8
#define R_MISC3          0x19CC

#define BIT(n) (1u << (n))

#define MASTER_PCLKSEL_SRDS BIT(12)
#define MASTER_IRQMOD2_EN   BIT(11)
#define MASTER_IRQMOD1_EN   BIT(10)
#define MASTER_SYSALVTIMER  BIT(7)
#define MASTER_OOB_DIS      BIT(6)
#define MASTER_WAKEN_25M    BIT(5)
#define MASTER_DMA_MAC_RST  BIT(0)

#define PHY_CTRL_100AB_EN   BIT(17)
#define PHY_CTRL_POWER_DOWN BIT(14)
#define PHY_CTRL_PLL_ON     BIT(13)
#define PHY_CTRL_RST_ANALOG BIT(12)
#define PHY_CTRL_HIB_PULSE  BIT(11)
#define PHY_CTRL_HIB_EN     BIT(10)
#define PHY_CTRL_IDDQ       BIT(7)
#define PHY_CTRL_GATE_25M   BIT(5)
#define PHY_CTRL_LED_MODE   BIT(2)
#define PHY_CTRL_DSPRST_OUT BIT(0)
#define PHY_CTRL_CLS        (PHY_CTRL_LED_MODE | PHY_CTRL_100AB_EN | PHY_CTRL_PLL_ON)

#define MAC_STS_IDLE        0xF     /* TXQ, RXQ, TXMAC, RXMAC busy */

#define MDIO_MODE_EXT       BIT(30)
#define MDIO_BUSY           BIT(27)
#define MDIO_CLK_SHIFT      24
#define MDIO_CLK_25MD4      0
#define MDIO_CLK_25MD128    7
#define MDIO_START          BIT(23)
#define MDIO_SPRES_PRMBL    BIT(22)
#define MDIO_OP_READ        BIT(21)
#define MDIO_REG_SHIFT      16

#define MAC_CTRL_WOLSPED_SWEN BIT(30)
#define MAC_CTRL_MHASH_HI5B   BIT(29)
#define MAC_CTRL_BRD_EN       BIT(26)
#define MAC_CTRL_SPEED_SHIFT  20
#define MAC_CTRL_SPEED_MASK   (3u << 20)
#define MAC_CTRL_SPEED_10_100 1u
#define MAC_CTRL_SPEED_1000   2u
#define MAC_CTRL_PRMBLEN_SHIFT 10
#define MAC_CTRL_PCRCE        BIT(7)
#define MAC_CTRL_CRCE         BIT(6)
#define MAC_CTRL_FULLD        BIT(5)
#define MAC_CTRL_RXFC_EN      BIT(3)
#define MAC_CTRL_TXFC_EN      BIT(2)
#define MAC_CTRL_RX_EN        BIT(1)
#define MAC_CTRL_TX_EN        BIT(0)

#define TXQ0_EN             BIT(5)
#define RXQ0_EN             BIT(31)

#define PMCTRL_L0S_EN       BIT(12)
#define PMCTRL_L1_EN        BIT(3)
#define PMCTRL_ASPM_FCEN    BIT(30)

#define DRV_PHY_SHIFT       21
#define DRV_PHY_MASK        (0xFFu << 21)
#define DRV_PHY_AUTO        BIT(28)
#define DRV_PHY_1000        BIT(27)
#define DRV_PHY_100         BIT(26)
#define DRV_PHY_10          BIT(25)
#define DRV_PHY_DUPLEX      BIT(24)
#define PHY_INITED          0x003F

/* PHY (MII) registers */
#define MII_BMCR            0x00
#define MII_BMSR            0x01
#define MII_ADVERTISE       0x04
#define MII_CTRL1000        0x09
#define MII_GIGA_PSSR       0x11
#define MII_IER             0x12
#define MII_ISR             0x13
#define MII_DBG_ADDR        0x1D
#define MII_DBG_DATA        0x1E

#define PSSR_RESOLVED       0x0800
#define PSSR_FULL           0x2000
#define PSSR_SPEED          0xC000
#define PSSR_100            0x4000
#define PSSR_1000           0x8000

#define MIIDBG_ANACTRL      0x00
#define MIIDBG_SYSMODCTRL   0x04
#define MIIDBG_SRDSYSMOD    0x05
#define MIIDBG_TST10BTCFG   0x12
#define MIIDBG_AZ_ANADECT   0x15
#define MIIDBG_AGC          0x23
#define MIIDBG_LEGCYPS      0x29
#define MIIDBG_TST100BTCFG  0x36
#define MIIDBG_GREENCFG2    0x3D
#define MIIEXT_PCS          3
#define MIIEXT_ANEG         7
#define MIIEXT_CLDCTRL6     0x8006
#define MIIEXT_VDRVBIAS     0x8062
#define MIIEXT_LOCAL_EEEADV 0x3C
#define MIIEXT_AFE          0x801A
#define MIIEXT_S3DIG10      0x8023
#define MIIEXT_NLP78        0x8027
#define AFE_10BT_100M_TH    0x0040

/* rev field of PCI revision ID: bits 7:3 */
#define REV_A0 0
#define REV_A1 1
#define REV_B0 2
#define REV_C0 3

/* descriptor rings */
#define NTX 64
#define NRX 64
#define BUFSZ 2048
#define RXBUF_LEN 1544      /* ALIGN(1500 + 14 + 4 + 4 + 16, 8) */
#define RAW_MTU 1522        /* 1500 + 14 + 4 (FCS) + 4 (VLAN) */

typedef struct {
    uint16_t len, vlan;
    uint32_t word1;
    uint64_t addr;
} __attribute__((packed)) tpd_t;

typedef struct {
    uint32_t word0, rss_hash, word2, word3;
} __attribute__((packed)) rrd_t;

#define TPD_EOP          BIT(31)
#define RRD_UPDATED      BIT(31)
#define RRD_ERR_LEN      BIT(30)
#define RRD_ERR_RES      BIT(20)
#define RRD_NOR(w0)      (((w0) >> 16) & 0xF)
#define RRD_SI(w0)       (((w0) >> 20) & 0xFFF)
#define RRD_PKTLEN(w3)   ((w3) & 0x3FFF)

static struct {
    tpd_t tpd[NTX];
    rrd_t rrd[NRX];
    uint64_t rfd[NRX];
} g_ring __attribute__((aligned(4096)));
static uint8_t g_rxbuf[NRX][BUFSZ] __attribute__((aligned(4096)));
static uint8_t g_txbuf[NTX][BUFSZ] __attribute__((aligned(4096)));

static volatile uint8_t *g_mmio;
static pci_dev_t g_pci;
static int g_rev, g_with_cr, g_giga;
static uint32_t g_rx_ctrl;
static int g_speed, g_full;         /* 0 = no link; 10/100/1000 */
static unsigned g_tx_w, g_tx_r, g_rx_r;
static uint64_t g_next_link_check;

static inline uint32_t rd(uint32_t r) { __asm__ volatile("" ::: "memory"); return *(volatile uint32_t *)(g_mmio + r); }
static inline void wr(uint32_t r, uint32_t v) { __asm__ volatile("" ::: "memory"); *(volatile uint32_t *)(g_mmio + r) = v; }
static inline uint16_t rd16(uint32_t r) { __asm__ volatile("" ::: "memory"); return *(volatile uint16_t *)(g_mmio + r); }
static inline void wr16(uint32_t r, uint16_t v) { __asm__ volatile("" ::: "memory"); *(volatile uint16_t *)(g_mmio + r) = v; }

static void udelay(uint64_t us)
{
    uint64_t end = rdtsc() + g_tsc_hz / 1000000 * us;
    while (rdtsc() < end)
        cpu_relax();
}

static int is_rev_a(void) { return g_rev == REV_A0 || g_rev == REV_A1; }

/* ---- MDIO ---- */
static int mdio_wait(void)
{
    for (int i = 0; i < 120; i++) {
        if (!(rd(R_MDIO) & MDIO_BUSY))
            return 0;
        udelay(10);
    }
    return -1;
}

static uint32_t mdio_clk(void)
{
    /* slow clock while the PHY may be hibernating (no link) */
    return (g_speed ? MDIO_CLK_25MD4 : MDIO_CLK_25MD128) << MDIO_CLK_SHIFT;
}

static int phy_read_core(int ext, uint8_t dev, uint16_t reg, uint16_t *v)
{
    uint32_t val;
    *v = 0;
    if (ext) {
        wr(R_MDIO_EXTN, (uint32_t)dev << 16 | reg);
        val = MDIO_SPRES_PRMBL | MDIO_START | MDIO_MODE_EXT | MDIO_OP_READ | mdio_clk();
    } else {
        val = MDIO_SPRES_PRMBL | mdio_clk() | (uint32_t)reg << MDIO_REG_SHIFT | MDIO_START |
              MDIO_OP_READ;
    }
    wr(R_MDIO, val);
    if (mdio_wait())
        return -1;
    *v = (uint16_t)rd(R_MDIO);
    return 0;
}

static int phy_write_core(int ext, uint8_t dev, uint16_t reg, uint16_t data)
{
    uint32_t val;
    if (ext) {
        wr(R_MDIO_EXTN, (uint32_t)dev << 16 | reg);
        val = MDIO_SPRES_PRMBL | mdio_clk() | data | MDIO_START | MDIO_MODE_EXT;
    } else {
        val = MDIO_SPRES_PRMBL | mdio_clk() | (uint32_t)reg << MDIO_REG_SHIFT | data | MDIO_START;
    }
    wr(R_MDIO, val);
    return mdio_wait();
}

static int phy_read(uint16_t reg, uint16_t *v) { return phy_read_core(0, 0, reg, v); }
static int phy_write(uint16_t reg, uint16_t v) { return phy_write_core(0, 0, reg, v); }
static int phy_read_ext(uint8_t dev, uint16_t reg, uint16_t *v) { return phy_read_core(1, dev, reg, v); }
static int phy_write_ext(uint8_t dev, uint16_t reg, uint16_t v) { return phy_write_core(1, dev, reg, v); }

static int phy_read_dbg(uint16_t reg, uint16_t *v)
{
    return phy_write(MII_DBG_ADDR, reg) ? -1 : phy_read(MII_DBG_DATA, v);
}

static int phy_write_dbg(uint16_t reg, uint16_t v)
{
    return phy_write(MII_DBG_ADDR, reg) ? -1 : phy_write(MII_DBG_DATA, v);
}

/* ---- MAC address ---- */
static int read_mac(uint8_t mac[6])
{
    uint32_t m0 = rd(R_STAD0), m1 = rd(R_STAD1);
    mac[0] = (uint8_t)(m1 >> 8);
    mac[1] = (uint8_t)m1;
    mac[2] = (uint8_t)(m0 >> 24);
    mac[3] = (uint8_t)(m0 >> 16);
    mac[4] = (uint8_t)(m0 >> 8);
    mac[5] = (uint8_t)m0;
    int zero = !(mac[0] | mac[1] | mac[2] | mac[3] | mac[4] | mac[5]);
    return !zero && !(mac[0] & 1);      /* valid unicast */
}

static int wait_clear(uint32_t reg, uint32_t bits, uint32_t *val)
{
    for (int i = 0; i < 100; i++) {
        uint32_t v = rd(reg);
        if (!(v & bits)) {
            if (val)
                *val = v;
            return 0;
        }
        udelay(1000);
    }
    return -1;
}

static int perm_mac(uint8_t mac[6])
{
    uint32_t v;
    if (read_mac(mac))
        return 0;
    /* reload from eFuse */
    if (!wait_clear(R_SLD, BIT(12) | BIT(11), &v)) {
        wr(R_SLD, v | BIT(11));
        if (!wait_clear(R_SLD, BIT(11), 0) && read_mac(mac))
            return 0;
    }
    /* then from flash / EEPROM if one exists */
    v = rd(R_EFLD);
    if (v & (BIT(10) | BIT(9))) {
        if (!wait_clear(R_EFLD, BIT(5) | BIT(0), &v)) {
            wr(R_EFLD, v | BIT(0));
            if (!wait_clear(R_EFLD, BIT(0), 0) && read_mac(mac))
                return 0;
        }
    }
    return -1;
}

static void set_mac(const uint8_t mac[6])
{
    wr(R_STAD0, (uint32_t)mac[2] << 24 | (uint32_t)mac[3] << 16 | (uint32_t)mac[4] << 8 | mac[5]);
    wr(R_STAD1, (uint32_t)mac[0] << 8 | mac[1]);
}

/* ---- reset / configuration (Linux alx hw.c) ---- */
static void enable_aspm(int l0s, int l1)
{
    uint32_t pm = rd(R_PMCTRL);
    pm = (pm & ~(0xFu << 24)) | (0xCu << 24);            /* LCKDET_TIMER */
    pm |= BIT(15) | BIT(13) | BIT(6);                    /* RCVR_WT_1US, L1_CLKSW_EN, L1_SRDSRX_PWD */
    pm = (pm & ~(0xFu << 20)) | (0xFu << 20);            /* L1REQ_TO */
    pm = (pm & ~(0x7u << 16)) | (4u << 16);              /* L1_TIMER 16 us */
    pm &= ~(BIT(4) | BIT(5) | BIT(7) | BIT(29) | BIT(31) | PMCTRL_L0S_EN | PMCTRL_L1_EN |
            PMCTRL_ASPM_FCEN | BIT(19) | BIT(11));
    if (is_rev_a() && g_with_cr)
        pm |= BIT(4) | BIT(5);                           /* L1_SRDS_EN, L1_SRDSPLL_EN */
    if (l0s)
        pm |= PMCTRL_L0S_EN | PMCTRL_ASPM_FCEN;
    if (l1)
        pm |= PMCTRL_L1_EN | PMCTRL_ASPM_FCEN;
    wr(R_PMCTRL, pm);
}

static void reset_pcie(void)
{
    /* Linux: make sure memory/IO/bus-master are on and INTx is not disabled
     * (workaround for BIOSes that set MMRBC incorrectly) */
    uint16_t cmd = pci_read16(&g_pci, 0x04);
    if ((cmd & 7) != 7 || (cmd & 0x400))
        pci_write16(&g_pci, 0x04, (uint16_t)((cmd | 7) & ~0x400));

    wr(R_WOL0, 0);
    wr(R_PDLL_TRNS1, rd(R_PDLL_TRNS1) & ~BIT(11));       /* D3PLLOFF_EN */
    wr(R_UE_SVRT, rd(R_UE_SVRT) & ~(BIT(4) | BIT(13)));   /* mask DLPROT / FCPROT errors */

    uint32_t v = rd(R_MASTER);
    if (is_rev_a() && g_with_cr) {
        if (!(v & MASTER_WAKEN_25M) || !(v & MASTER_PCLKSEL_SRDS))
            wr(R_MASTER, v | MASTER_PCLKSEL_SRDS | MASTER_WAKEN_25M);
    } else {
        if (!(v & MASTER_WAKEN_25M) || (v & MASTER_PCLKSEL_SRDS))
            wr(R_MASTER, (v & ~MASTER_PCLKSEL_SRDS) | MASTER_WAKEN_25M);
    }
    /* Linux enables L0s/L1 here; a polled driver that sits idle for minutes
     * while the model thinks gains nothing from link power states but exit
     * latency, so keep them off */
    enable_aspm(0, 0);
    udelay(10);
}

static void reset_osc(void)
{
    uint32_t v = rd(R_MISC3);
    wr(R_MISC3, (v & ~BIT(1)) | BIT(0));                 /* 25M_BY_SW off, 25M_NOTO_INTNL */
    v = rd(R_MISC);
    if (g_rev >= REV_B0) {
        v = (v & ~(0x7u << 21)) | (0x7u << 21);          /* PSW_OCP default */
        v &= ~BIT(3);                                    /* INTNLOSC_OPEN: 0 -> 1 latches */
        wr(R_MISC, v);
        wr(R_MISC, v | BIT(3));
        uint32_t v2 = rd(R_MISC2) & ~BIT(0);             /* CALB_START */
        wr(R_MISC2, v2);
        wr(R_MISC2, v2 | BIT(0));
    } else {
        v &= ~BIT(3);
        if (is_rev_a())
            v &= ~BIT(12);                               /* ISO_EN */
        wr(R_MISC, v | BIT(3));
        wr(R_MISC, v);
    }
    udelay(20);
}

static int stop_mac(void)
{
    wr(R_RXQ0, rd(R_RXQ0) & ~RXQ0_EN);
    wr(R_TXQ0, rd(R_TXQ0) & ~TXQ0_EN);
    udelay(40);
    g_rx_ctrl &= ~(MAC_CTRL_RX_EN | MAC_CTRL_TX_EN);
    wr(R_MAC_CTRL, g_rx_ctrl);
    for (int i = 0; i < 50; i++) {
        if (!(rd(R_MAC_STS) & MAC_STS_IDLE))
            return 0;
        udelay(10);
    }
    return -1;
}

static int reset_mac(void)
{
    int a_cr = is_rev_a() && g_with_cr;
    uint32_t pm = 0, v;
    wr(R_MSIX_MASK, 0xFFFFFFFF);
    wr(R_IMR, 0);
    wr(R_ISR, BIT(31));                                  /* ISR_DIS */
    if (stop_mac())
        return -1;
    wr(R_RFD_PIDX, 1);                                   /* MAC reset workaround */
    if (a_cr) {
        pm = rd(R_PMCTRL);
        if (pm & (PMCTRL_L1_EN | PMCTRL_L0S_EN))
            wr(R_PMCTRL, pm & ~(PMCTRL_L1_EN | PMCTRL_L0S_EN));
    }
    wr(R_MASTER, rd(R_MASTER) | MASTER_DMA_MAC_RST | MASTER_OOB_DIS);
    udelay(10);
    int i;
    for (i = 0; i < 50; i++) {
        if (rd(R_RFD_PIDX) == 0)
            break;
        udelay(10);
    }
    for (; i < 50; i++) {
        v = rd(R_MASTER);
        if (!(v & MASTER_DMA_MAC_RST))
            break;
        udelay(10);
    }
    if (i == 50)
        return -1;
    udelay(10);
    if (a_cr) {
        wr(R_MASTER, v | MASTER_PCLKSEL_SRDS);
        if (pm & (PMCTRL_L1_EN | PMCTRL_L0S_EN))
            wr(R_PMCTRL, pm);
    }
    reset_osc();
    v = rd(R_MISC3);
    wr(R_MISC3, (v & ~BIT(1)) | BIT(0));
    v = rd(R_MISC) & ~BIT(3);
    if (is_rev_a())
        v &= ~BIT(12);
    wr(R_MISC, v);
    udelay(20);
    wr(R_MAC_CTRL, g_rx_ctrl);
    wr(R_SERDES, rd(R_SERDES) | BIT(17) | BIT(18));      /* MAC/PHY clock slowdown */
    return 0;
}

static void reset_phy(void)
{
    uint32_t v = rd(R_PHY_CTRL);
    v &= ~(PHY_CTRL_DSPRST_OUT | PHY_CTRL_IDDQ | PHY_CTRL_GATE_25M | PHY_CTRL_POWER_DOWN |
           PHY_CTRL_CLS);
    v |= PHY_CTRL_RST_ANALOG | PHY_CTRL_HIB_PULSE | PHY_CTRL_HIB_EN;
    wr(R_PHY_CTRL, v);
    udelay(10);
    wr(R_PHY_CTRL, v | PHY_CTRL_DSPRST_OUT);
    udelay(800);

    uint16_t pv;
    phy_write_dbg(MIIDBG_LEGCYPS, 0x129D);
    phy_write_dbg(MIIDBG_SYSMODCTRL, 0xBB8B);
    phy_write_ext(MIIEXT_PCS, MIIEXT_VDRVBIAS, 0x3);
    wr(R_LPI_CTRL, rd(R_LPI_CTRL) & ~BIT(0));            /* no EEE */
    phy_write_ext(MIIEXT_ANEG, MIIEXT_LOCAL_EEEADV, 0);
    phy_write_dbg(MIIDBG_TST10BTCFG, 0x4C04);
    phy_write_dbg(MIIDBG_SRDSYSMOD, 0x2C46);
    phy_write_dbg(MIIDBG_TST100BTCFG, 0xE12C);
    phy_write_dbg(MIIDBG_ANACTRL, 0x02EF);
    phy_read_dbg(MIIDBG_GREENCFG2, &pv);
    phy_write_dbg(MIIDBG_GREENCFG2, pv & ~0x0080);
    phy_write_ext(MIIEXT_ANEG, MIIEXT_NLP78, 0x8A05);
    phy_write_ext(MIIEXT_ANEG, MIIEXT_S3DIG10, 0);
    phy_write(MII_IER, 0x0400 | 0x0800);                 /* link up/down */
}

static uint32_t our_phy_cfg(void)
{
    /* what alx_setup_speed_duplex stores in DRV for "autoneg, everything" */
    return DRV_PHY_AUTO | DRV_PHY_10 | DRV_PHY_100 | DRV_PHY_DUPLEX;
}

static int phy_configured(void)
{
    if (!(rd(R_PHY_CTRL) & PHY_CTRL_DSPRST_OUT))
        return 0;
    uint32_t hw = rd(R_DRV) & DRV_PHY_MASK;
    if (!hw || hw != (our_phy_cfg() & DRV_PHY_MASK))
        return 0;
    uint16_t v;
    return !phy_read(MII_DBG_ADDR, &v) && v == PHY_INITED;
}

static int setup_speed_duplex(void)
{
    phy_write(MII_DBG_ADDR, 0);
    uint32_t drv = rd(R_DRV) & ~DRV_PHY_MASK;
    /* CSMA, 10/100 half+full, symmetric pause */
    uint16_t adv = 0x0001 | 0x0020 | 0x0040 | 0x0080 | 0x0100 | 0x0400;
    uint16_t giga = g_giga ? 0x0200 : 0;                 /* 1000BASE-T full */
    int err = phy_write(MII_ADVERTISE, adv) || phy_write(MII_CTRL1000, giga) ||
              phy_write(MII_BMCR, 0x8000 | 0x1000 | 0x0200);     /* reset, AN enable, restart */
    if (!err) {
        phy_write(MII_DBG_ADDR, PHY_INITED);
        drv |= our_phy_cfg();
    }
    wr(R_DRV, drv);
    return err ? -1 : 0;
}

static void configure(const uint8_t mac[6])
{
    set_mac(mac);
    wr(R_CLK_GATE, 0x3F);                                /* all clock gates on */
    if (g_rev >= REV_B0)
        wr(R_IDLE_DECISN, 0x400);
    wr(R_SMB_TIMER, 400 * 500);
    wr(R_MASTER, rd(R_MASTER) | MASTER_IRQMOD2_EN | MASTER_IRQMOD1_EN | MASTER_SYSALVTIMER);
    wr(R_IRQ_MODU_TIMER, 200 >> 1);
    wr(R_INT_RETRIG, 20000);
    wr(R_TINT_TPD_THR, NTX / 3);
    wr(R_TINT_TIMER, 200);
    wr(R_MTU, RAW_MTU);
    wr(R_TXQ1, ((RAW_MTU + 7) >> 3) | BIT(11));          /* ERRLGPKT_DROP_EN */

    /* PCIe max read request: the chip wants >= 512 bytes */
    uint32_t max_payload = 2;
    int pcie = pci_find_cap(&g_pci, 0x10);
    if (pcie) {
        uint16_t dc = pci_read16(&g_pci, (uint8_t)(pcie + 8));
        uint32_t mrrs = (dc >> 12) & 7;                  /* 128 << mrrs bytes */
        if (mrrs < 2) {
            pci_write16(&g_pci, (uint8_t)(pcie + 8), (uint16_t)((dc & ~0x7000) | (2u << 12)));
            mrrs = 2;
        }
        max_payload = (128u << mrrs) >> 8;
        if (max_payload > 7)
            max_payload = 7;
    }
    wr(R_TXQ0, 5u | BIT(6) | BIT(7) | BIT(4) | 0x200u << 16);   /* TPD burst, enhanced mode */
    wr(R_HQTPD, 5u | 5u << 4 | 5u << 8 | BIT(31));

    uint32_t rxf = (rd(R_SRAM5) & 0xFFF) << 3, xoff = 1536 >> 3, xon;
    xon = rxf > 8192 ? (rxf - 3212) >> 3 : (rxf - 1536) >> 3;
    wr(R_RXQ2, xoff << 16 | (xon & 0xFFF));
    uint32_t rxq = 8u << 20 | 0x100u << 8 | 0x3Cu | BIT(7);    /* RFD prefetch, IDT, hash types, IPv6 parse */
    if (g_giga)
        rxq |= 3;                                        /* ASPM threshold 100M */
    wr(R_RXQ0, rxq);                                     /* RSS hash left disabled */
    uint32_t chans = g_rev >= REV_B0 ? 4 : 2;
    wr(R_DMA, 4u | BIT(10) | max_payload << 4 | 4u << 16 | 15u << 11 | (chans - 1) << 26);
    wr(R_WRR, 3u << 29 | 4u | 4u << 8 | 4u << 16 | 4u << 24);

    wr(R_HASH_TBL0, 0);
    wr(R_HASH_TBL1, 0);
    wr(R_MAC_CTRL, g_rx_ctrl);
}

static void init_rings(void)
{
    memset(&g_ring, 0, sizeof(g_ring));
    for (int i = 0; i < NRX; i++)
        g_ring.rfd[i] = (uint64_t)(uintptr_t)g_rxbuf[i];
    uint64_t base = (uint64_t)(uintptr_t)&g_ring;
    wr(R_TPD_PRI0_ADDR, (uint32_t)(uintptr_t)g_ring.tpd);
    wr(R_RRD_ADDR_LO, (uint32_t)(uintptr_t)g_ring.rrd);
    wr(R_RFD_ADDR_LO, (uint32_t)(uintptr_t)g_ring.rfd);
    wr(R_TX_BASE_HI, (uint32_t)(base >> 32));
    wr(R_TPD_RING_SZ, NTX);
    wr(R_RX_BASE_HI, (uint32_t)(base >> 32));
    wr(R_RRD_RING_SZ, NRX);
    wr(R_RFD_RING_SZ, NRX);
    wr(R_RFD_BUF_SZ, RXBUF_LEN);
    wr(R_SRAM9, BIT(0));                                 /* load ring pointers */
    g_tx_w = g_tx_r = g_rx_r = 0;
    __asm__ volatile("sfence" ::: "memory");
    wr16(R_RFD_PIDX, NRX - 1);                           /* all but one buffer to the chip */
}

static void start_mac(void)
{
    wr(R_RXQ0, rd(R_RXQ0) | RXQ0_EN);
    wr(R_TXQ0, rd(R_TXQ0) | TXQ0_EN);
    uint32_t mac = g_rx_ctrl;
    if (g_full)
        mac |= MAC_CTRL_FULLD;
    else
        mac &= ~MAC_CTRL_FULLD;
    mac = (mac & ~MAC_CTRL_SPEED_MASK) |
          (g_speed == 1000 ? MAC_CTRL_SPEED_1000 : MAC_CTRL_SPEED_10_100) << MAC_CTRL_SPEED_SHIFT;
    mac |= MAC_CTRL_TX_EN | MAC_CTRL_RX_EN;
    g_rx_ctrl = mac;
    wr(R_MAC_CTRL, mac);
}

static void post_phy_link(void)
{
    if (g_rev != REV_B0 && !is_rev_a())
        return;
    uint16_t v, len, agc;
    if (g_speed) {
        phy_read_ext(MIIEXT_PCS, MIIEXT_CLDCTRL6, &v);
        len = v & 0xFF;
        phy_read_dbg(MIIDBG_AGC, &v);
        agc = (v >> 8) & 0x3F;
        int longcable = (g_speed == 1000 && (len > 116 || (len == 0 && agc > 40))) ||
                        (g_speed == 100 && (len > 152 || (len == 0 && agc > 44)));
        phy_write_dbg(MIIDBG_AZ_ANADECT, longcable ? 0x3210 : 0x3220);
        phy_read_ext(MIIEXT_ANEG, MIIEXT_AFE, &v);
        phy_write_ext(MIIEXT_ANEG, MIIEXT_AFE,
                      longcable ? (uint16_t)(v | AFE_10BT_100M_TH) : (uint16_t)(v & ~AFE_10BT_100M_TH));
    } else {
        phy_read_ext(MIIEXT_ANEG, MIIEXT_AFE, &v);
        phy_write_ext(MIIEXT_ANEG, MIIEXT_AFE, (uint16_t)(v & ~AFE_10BT_100M_TH));
    }
}

static uint8_t g_mac[6];

/* poll the PHY; on a change bring the MAC up (or reset it on link loss) */
static void check_link(void)
{
    uint16_t bmsr, pssr, isr;
    phy_read(MII_ISR, &isr);                             /* clear PHY interrupt status */
    int old = g_speed;
    if (phy_read(MII_BMSR, &bmsr) || phy_read(MII_BMSR, &bmsr))     /* latched: read twice */
        return;
    int speed = 0, full = 0;
    if ((bmsr & 0x0004) && !phy_read(MII_GIGA_PSSR, &pssr) && (pssr & PSSR_RESOLVED)) {
        speed = (pssr & PSSR_SPEED) == PSSR_1000 ? 1000 : (pssr & PSSR_SPEED) == PSSR_100 ? 100 : 10;
        full = !!(pssr & PSSR_FULL);
    }
    if (speed == old && (!speed || full == g_full))
        return;
    g_speed = speed;
    g_full = full;
    if (speed) {
        post_phy_link();
        start_mac();
    } else {
        /* link lost: everything the MAC knew is reset, set it up again */
        reset_mac();
        configure(g_mac);
        init_rings();
        post_phy_link();
    }
}

static void poll_link(void)
{
    uint64_t now = rdtsc();
    if (now < g_next_link_check)
        return;
    g_next_link_check = now + g_tsc_hz / 4;              /* 4 Hz */
    check_link();
}

static int alx_link_up(void)
{
    if (!g_mmio)
        return 0;
    poll_link();
    return g_speed != 0;
}

static int alx_init(uint8_t mac[6], char *desc, size_t cap)
{
    static const uint16_t ids[] = {
        0x1091, /* AR8161 */  0x1090, /* AR8162 */  0x10A1, /* AR8171 */  0x10A0, /* AR8172 */
        0xE091, /* Killer E2200 */  0xE0A1, /* E2400 */  0xE0B1, /* E2500 */  0,
    };
    if (!pci_find(0x1969, ids, &g_pci))
        return -1;
    uint64_t base = pci_bar_mem(&g_pci, 0);
    if (!base || page_set_type(base, 0x40000, MEM_UC))
        return -1;
    pci_enable(&g_pci);
    uint8_t revid = (uint8_t)pci_read32(&g_pci, 0x08);
    g_rev = revid >> 3;
    g_with_cr = revid & 1;
    g_giga = g_pci.device & 1;
    if (g_rev > REV_C0)
        return -1;
    g_mmio = (volatile uint8_t *)(uintptr_t)base;
    g_speed = 0;
    g_rx_ctrl = MAC_CTRL_WOLSPED_SWEN | MAC_CTRL_MHASH_HI5B | MAC_CTRL_BRD_EN | MAC_CTRL_PCRCE |
                MAC_CTRL_CRCE | MAC_CTRL_RXFC_EN | MAC_CTRL_TXFC_EN | 7u << MAC_CTRL_PRMBLEN_SHIFT;

    reset_pcie();
    int configured = phy_configured();
    if (!configured)
        reset_phy();
    if (reset_mac()) {
        g_mmio = 0;
        return -1;
    }
    if (!configured && setup_speed_duplex()) {
        g_mmio = 0;
        return -1;
    }
    if (perm_mac(mac)) {
        /* no programmed address: a random locally administered one */
        uint64_t t = rdtsc();
        mac[0] = 0x02;
        for (int i = 1; i < 6; i++)
            mac[i] = (uint8_t)(t >> (8 * i));
    }
    memcpy(g_mac, mac, 6);
    configure(mac);
    init_rings();
    wr(R_ISR, ~BIT(31));                                 /* clear stale status */
    g_next_link_check = 0;
    check_link();
    k_snprintf(desc, cap, "Atheros %s (%04x rev %d) at %02x:%02x.%d", g_giga ? "AR8161/71" : "AR8162/72",
               g_pci.device, g_rev, g_pci.bus, g_pci.dev, g_pci.fn);
    return 0;
}

static int alx_send(const void *frame, size_t len)
{
    if (!g_mmio || len > BUFSZ)
        return -1;
    unsigned next = (g_tx_w + 1) % NTX;
    for (int spin = 0; next == (g_tx_r = rd16(R_TPD_PRI0_CIDX) % NTX); spin++) {
        if (spin > 20000) {
            g_nic_stats.tx_busy++;
            return -1;
        }
        udelay(1);
    }
    memcpy(g_txbuf[g_tx_w], frame, len);
    if (len < 60) {             /* pad runts: the MAC does not */
        memset(g_txbuf[g_tx_w] + len, 0, 60 - len);
        len = 60;
    }
    tpd_t *t = &g_ring.tpd[g_tx_w];
    t->len = (uint16_t)len;
    t->vlan = 0;
    t->word1 = TPD_EOP;
    t->addr = (uint64_t)(uintptr_t)g_txbuf[g_tx_w];
    __asm__ volatile("sfence" ::: "memory");
    g_tx_w = next;
    wr16(R_TPD_PRI0_PIDX, (uint16_t)g_tx_w);
    return 0;
}

static size_t alx_recv(void *buf, size_t cap)
{
    if (!g_mmio)
        return 0;
    poll_link();
    for (;;) {
        volatile rrd_t *r = &g_ring.rrd[g_rx_r];
        uint32_t w3 = r->word3;
        if (!(w3 & RRD_UPDATED))
            return 0;
        __asm__ volatile("lfence" ::: "memory");
        uint32_t w0 = r->word0;
        if (RRD_SI(w0) != g_rx_r || RRD_NOR(w0) != 1) {
            /* the chip and we disagree about the ring: start it over */
            g_nic_stats.rx_dropped++;
            reset_mac();
            configure(g_mac);
            init_rings();
            if (g_speed)
                start_mac();
            return 0;
        }
        size_t len = RRD_PKTLEN(w3);
        len = len >= 4 ? len - 4 : 0;                    /* strip FCS */
        int ok = !(w3 & (RRD_ERR_RES | RRD_ERR_LEN)) && len && len <= cap && len <= RXBUF_LEN;
        if (ok)
            memcpy(buf, g_rxbuf[g_rx_r], len);
        else
            g_nic_stats.rx_dropped++;
        r->word3 = 0;
        g_rx_r = (g_rx_r + 1) % NRX;
        __asm__ volatile("sfence" ::: "memory");
        /* the buffer we just emptied goes back: producer = one behind the reader */
        wr16(R_RFD_PIDX, (uint16_t)((g_rx_r + NRX - 1) % NRX));
        if (ok)
            return len;
    }
}

const nic_driver_t nic_alx = { "alx", alx_init, alx_link_up, alx_send, alx_recv, 0 };
