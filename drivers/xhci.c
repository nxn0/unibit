/* drivers/xhci.c - USB 3 eXtensible Host Controller (xHCI 1.x), polled.
 *
 * One controller, devices on root ports only (a phone or keyboard plugged
 * straight into the machine; no hub driver). Interrupts stay off: the event
 * ring is walked from usb_poll(), which the network stack and the console
 * input loop call. Hot-plug is handled because enabling "USB tethering" on a
 * phone makes it disconnect and come back with a different configuration.
 *
 * Firmware hand-off follows the spec (USB Legacy Support capability), and on
 * Intel 7/8/9-series PCHs the USB 2 ports are switched from EHCI to xHCI the
 * way Linux's usb_enable_intel_xhci_ports() does.
 *
 * All DMA structures are static (in the kernel image, below 4 GiB), so a
 * controller without 64-bit addressing works too.
 */
#include "usb.h"
#include "pci.h"
#include "../kernel/lib.h"
#include "../kernel/mem.h"
#include "../arch/x86_64/cpu.h"
#include "../arch/x86_64/paging.h"

/* ---- TRBs ---- */
typedef struct {
    uint64_t p;
    uint32_t s, c;
} __attribute__((packed, aligned(16))) trb_t;

#define TRB_NORMAL 1
#define TRB_SETUP 2
#define TRB_DATA 3
#define TRB_STATUS 4
#define TRB_LINK 6
#define TRB_ENABLE_SLOT 9
#define TRB_DISABLE_SLOT 10
#define TRB_ADDRESS_DEV 11
#define TRB_CONFIG_EP 12
#define TRB_EVAL_CTX 13
#define TRB_RESET_EP 14
#define TRB_STOP_EP 15
#define TRB_SET_DEQ 16
#define TRB_EV_TRANSFER 32
#define TRB_EV_CMD 33
#define TRB_EV_PORT 34

#define C_TYPE(t) ((uint32_t)(t) << 10)
#define C_IOC (1u << 5)
#define C_ISP (1u << 2)
#define C_IDT (1u << 6)
#define C_TC (1u << 1)
#define C_SLOT(s) ((uint32_t)(s) << 24)
#define C_EP(e) ((uint32_t)(e) << 16)

#define CC_SUCCESS 1
#define CC_SHORT 13

/* ---- rings ---- */
#define RING_N 64               /* last entry is the link TRB */
#define EVT_N 256

typedef struct {
    trb_t *trb;
    unsigned enq;
    int pcs;
    int outstanding;
    uint32_t want[RING_N];      /* requested length per TRB */
    int tag[RING_N];
    uint8_t ep_addr;
} ring_t;

#define NRINGS (USB_MAX_DEVS * 6)
static trb_t g_ring_mem[NRINGS][RING_N] __attribute__((aligned(4096)));
static ring_t g_rings[NRINGS];
static uint8_t g_ring_used[NRINGS];

static trb_t g_cmd_trb[RING_N] __attribute__((aligned(4096)));
static trb_t g_evt[EVT_N] __attribute__((aligned(4096)));
static ring_t g_cmd;
static struct {
    uint64_t addr;
    uint32_t size, rsvd;
} g_erst[1] __attribute__((aligned(64)));
static uint64_t g_dcbaa[256] __attribute__((aligned(4096)));
static uint8_t g_out_ctx[USB_MAX_DEVS + 1][2048] __attribute__((aligned(4096)));
static uint8_t g_in_ctx[4096] __attribute__((aligned(4096)));
static uint8_t g_ctrl_buf[4096] __attribute__((aligned(4096)));
static uint64_t g_scratch_arr[256] __attribute__((aligned(4096)));

/* ---- controller state ---- */
static volatile uint8_t *g_cap, *g_op, *g_rt, *g_db;
static pci_dev_t g_pci;
static int g_on, g_csz, g_nports, g_max_slots;
static unsigned g_evt_deq;
static int g_evt_ccs;
static uint8_t g_port_usb3[256];
static uint64_t g_port_pending[4];      /* bitmap of ports with status changes */
static uint64_t g_next_scan;
static int g_in_enum;

/* the pending command */
static uint64_t g_cmd_ptr;
static volatile int g_cmd_done, g_cmd_code, g_cmd_slot;

/* devices: index = slot id (1..USB_MAX_DEVS) */
static usb_dev_t g_dev[USB_MAX_DEVS + 1];
static ring_t *g_dev_ring[USB_MAX_DEVS + 1][32];
/* ep0 synchronous transfer tracking */
static volatile int g_ep0_done, g_ep0_code;
static volatile uint32_t g_ep0_resid;
static unsigned g_ep0_status_idx, g_ep0_data_idx;

static const usb_driver_t *g_drivers[4];
static int g_ndrivers;

/* MMIO accessors are compiler barriers: the controller reads rings, contexts
 * and the segment table by DMA, so plain stores to them must not be sunk past
 * the register write that makes the controller look */
static inline uint32_t rd32(volatile uint8_t *b, uint32_t r)
{
    __asm__ volatile("" ::: "memory");
    return *(volatile uint32_t *)(b + r);
}
static inline void wr32(volatile uint8_t *b, uint32_t r, uint32_t v)
{
    __asm__ volatile("" ::: "memory");
    *(volatile uint32_t *)(b + r) = v;
}
static inline void wr64(volatile uint8_t *b, uint32_t r, uint64_t v)
{
    __asm__ volatile("" ::: "memory");
    *(volatile uint32_t *)(b + r) = (uint32_t)v;
    *(volatile uint32_t *)(b + r + 4) = (uint32_t)(v >> 32);
}

#define USBCMD 0x00
#define USBSTS 0x04
#define CRCR 0x18
#define DCBAAP 0x30
#define CONFIG 0x38
#define PORTSC(p) (0x400 + 0x10 * ((p) - 1))

#define PORT_CCS (1u << 0)
#define PORT_PED (1u << 1)
#define PORT_PR (1u << 4)
#define PORT_PP (1u << 9)
#define PORT_WPR (1u << 31)
#define PORT_PRC (1u << 21)
#define PORT_CHANGES 0x00FE0000u
#define PORT_NEUTRAL 0x0E00FFE9u    /* RO + RW-preserve bits; never RW1C, never PED */

extern const char *kcmdline_get(const char *key, char *out, int max);
static int g_debug;
#define DBG(...) do { if (g_debug) kprintf("  [usb] " __VA_ARGS__); } while (0)

static void spin_us(uint64_t us)
{
    uint64_t end = rdtsc() + g_tsc_hz / 1000000 * us;
    while (rdtsc() < end)
        cpu_relax();
}

static uint64_t now_ms(void) { return g_tsc_hz ? rdtsc() / (g_tsc_hz / 1000) : 0; }

/* ---- ring helpers ---- */
static void ring_init(ring_t *r, trb_t *mem)
{
    memset(mem, 0, sizeof(trb_t) * RING_N);
    memset(r, 0, sizeof(*r));
    r->trb = mem;
    r->pcs = 1;
}

static unsigned ring_push(ring_t *r, uint64_t p, uint32_t s, uint32_t c)
{
    unsigned idx = r->enq;
    volatile trb_t *t = &r->trb[idx];
    t->p = p;
    t->s = s;
    __asm__ volatile("" ::: "memory");
    t->c = (c & ~1u) | (uint32_t)r->pcs;
    if (++r->enq == RING_N - 1) {
        volatile trb_t *l = &r->trb[RING_N - 1];
        l->p = (uint64_t)(uintptr_t)r->trb;
        l->s = 0;
        __asm__ volatile("" ::: "memory");
        l->c = C_TYPE(TRB_LINK) | C_TC | (uint32_t)r->pcs;
        r->pcs ^= 1;
        r->enq = 0;
    }
    return idx;
}

static uint64_t ring_enq_ptr(const ring_t *r) { return (uint64_t)(uintptr_t)&r->trb[r->enq]; }

static ring_t *ring_alloc(void)
{
    for (int i = 0; i < NRINGS; i++)
        if (!g_ring_used[i]) {
            g_ring_used[i] = 1;
            ring_init(&g_rings[i], g_ring_mem[i]);
            return &g_rings[i];
        }
    return 0;
}

static void ring_free(ring_t *r)
{
    if (r)
        g_ring_used[r - g_rings] = 0;
}

static void doorbell(int slot, uint32_t target)
{
    __asm__ volatile("sfence" ::: "memory");
    wr32(g_db, (uint32_t)slot * 4, target);
}

/* context accessors (32- or 64-byte contexts) */
static uint32_t *ctx(uint8_t *base, int i) { return (uint32_t *)(base + i * g_csz); }

/* ---- events ---- */
static void handle_transfer(const volatile trb_t *e)
{
    int slot = (int)(e->c >> 24), dci = (int)((e->c >> 16) & 0x1F);
    int code = (int)(e->s >> 24);
    uint32_t resid = e->s & 0xFFFFFF;
    if (slot < 1 || slot > USB_MAX_DEVS || !g_dev[slot].present)
        return;
    ring_t *r = g_dev_ring[slot][dci];
    if (!r)
        return;
    uint64_t p = e->p, base = (uint64_t)(uintptr_t)r->trb;
    if (p < base || p >= base + sizeof(trb_t) * RING_N)
        return;
    unsigned idx = (unsigned)((p - base) / sizeof(trb_t));
    if (dci == 1) {
        if (idx == g_ep0_data_idx && code == CC_SHORT)
            g_ep0_resid = resid;
        if (idx == g_ep0_status_idx || (code != CC_SUCCESS && code != CC_SHORT)) {
            g_ep0_code = code;
            g_ep0_done = 1;
        }
        return;
    }
    if (r->outstanding > 0)
        r->outstanding--;
    usb_dev_t *d = &g_dev[slot];
    uint32_t want = r->want[idx];
    uint32_t got = resid <= want ? want - resid : 0;
    if (d->drv && d->drv->complete)
        d->drv->complete(d, r->ep_addr, r->tag[idx], code, got);
}

static void process_events(void)
{
    int any = 0;
    for (int guard = 0; guard < EVT_N * 2; guard++) {
        volatile trb_t *e = &g_evt[g_evt_deq];
        uint32_t c = e->c;
        if ((int)(c & 1) != g_evt_ccs)
            break;
        __asm__ volatile("lfence" ::: "memory");
        int type = (int)((c >> 10) & 0x3F);
        if (type == TRB_EV_CMD) {
            if (e->p == g_cmd_ptr) {
                g_cmd_code = (int)(e->s >> 24);
                g_cmd_slot = (int)(c >> 24);
                g_cmd_done = 1;
            }
        } else if (type == TRB_EV_TRANSFER) {
            handle_transfer(e);
        } else if (type == TRB_EV_PORT) {
            unsigned port = (unsigned)(e->p >> 24) & 0xFF;
            if (port && port < 256)
                g_port_pending[port / 64] |= 1ull << (port % 64);
        }
        if (++g_evt_deq == EVT_N) {
            g_evt_deq = 0;
            g_evt_ccs ^= 1;
        }
        any = 1;
    }
    if (any)
        wr64(g_rt, 0x20 + 0x18, (uint64_t)(uintptr_t)&g_evt[g_evt_deq] | (1u << 3));   /* ERDP, clear EHB */
}

static int command(uint64_t p, uint32_t s, uint32_t c)
{
    unsigned idx = ring_push(&g_cmd, p, s, c);
    g_cmd_ptr = (uint64_t)(uintptr_t)&g_cmd.trb[idx];
    g_cmd_done = 0;
    doorbell(0, 0);
    uint64_t end = now_ms() + 2000;
    while (!g_cmd_done) {
        process_events();
        if (now_ms() > end)
            return -1;
        cpu_relax();
    }
    return g_cmd_code;
}

void usb_delay_ms(int ms)
{
    uint64_t end = now_ms() + (uint64_t)ms;
    while (now_ms() < end) {
        if (g_on)
            process_events();
        spin_us(100);
    }
}

/* recover a halted / stuck endpoint: stop (or reset) it, skip what is queued */
static void ep_recover(int slot, int dci, int halted)
{
    ring_t *r = g_dev_ring[slot][dci];
    if (!r)
        return;
    if (halted)
        command(0, 0, C_TYPE(TRB_RESET_EP) | C_SLOT(slot) | C_EP(dci));
    else
        command(0, 0, C_TYPE(TRB_STOP_EP) | C_SLOT(slot) | C_EP(dci));
    command(ring_enq_ptr(r) | (uint64_t)r->pcs, 0, C_TYPE(TRB_SET_DEQ) | C_SLOT(slot) | C_EP(dci));
    r->outstanding = 0;
}

/* ---- control transfers ---- */
int usb_control(usb_dev_t *d, uint8_t rt, uint8_t req, uint16_t val, uint16_t idx, void *buf,
                uint16_t len, int timeout_ms)
{
    if (!d || !d->present || len > sizeof(g_ctrl_buf))
        return -1;
    int slot = d->slot, in = rt & 0x80;
    ring_t *r = g_dev_ring[slot][1];
    if (len && !in)
        memcpy(g_ctrl_buf, buf, len);
    uint32_t trt = len ? (in ? 3u : 2u) : 0u;
    uint64_t setup = (uint64_t)rt | (uint64_t)req << 8 | (uint64_t)val << 16 | (uint64_t)idx << 32 |
                     (uint64_t)len << 48;
    g_ep0_done = 0;
    g_ep0_resid = 0;
    g_ep0_data_idx = 0xFFFF;
    ring_push(r, setup, 8, C_TYPE(TRB_SETUP) | C_IDT | trt << 16);
    if (len)
        g_ep0_data_idx = ring_push(r, (uint64_t)(uintptr_t)g_ctrl_buf, len,
                                   C_TYPE(TRB_DATA) | (in ? (1u << 16) | C_ISP : 0));
    g_ep0_status_idx = ring_push(r, 0, 0, C_TYPE(TRB_STATUS) | C_IOC | ((len && in) ? 0 : (1u << 16)));
    doorbell(slot, 1);
    uint64_t end = now_ms() + (uint64_t)timeout_ms;
    while (!g_ep0_done) {
        process_events();
        if (!d->present)
            return -1;
        if (now_ms() > end) {
            ep_recover(slot, 1, 0);
            return -1;
        }
        cpu_relax();
    }
    if (g_ep0_code != CC_SUCCESS && g_ep0_code != CC_SHORT) {
        /* a STALL halts EP0 until it is reset; the queued status TRB is skipped */
        ep_recover(slot, 1, g_ep0_code == 6 || g_ep0_code == 3 || g_ep0_code == 4);
        return -1;
    }
    int got = len ? (int)(len - (g_ep0_resid <= len ? g_ep0_resid : len)) : 0;
    if (len && in)
        memcpy(buf, g_ctrl_buf, (size_t)got);
    return got;
}

int usb_get_descriptor(usb_dev_t *d, uint8_t type, uint8_t index, uint16_t lang, void *buf, uint16_t len)
{
    return usb_control(d, 0x80, 6, (uint16_t)(type << 8 | index), lang, buf, len, 1000);
}

int usb_get_config(usb_dev_t *d, int index, uint8_t *buf, int cap)
{
    uint8_t h[9];
    if (usb_get_descriptor(d, USB_DT_CONFIG, (uint8_t)index, 0, h, 9) < 9)
        return -1;
    int total = h[2] | h[3] << 8;
    if (total > cap)
        total = cap;
    if (total > 4096)
        total = 4096;
    int n = usb_get_descriptor(d, USB_DT_CONFIG, (uint8_t)index, 0, buf, (uint16_t)total);
    return n < 9 ? -1 : n;
}

int usb_set_interface(usb_dev_t *d, uint8_t iface, uint8_t alt)
{
    return usb_control(d, 0x01, 11, alt, iface, 0, 0, 1000) < 0 ? -1 : 0;
}

/* ---- endpoints ---- */
static int ep_dci(uint8_t addr) { return (addr & 0x0F) * 2 + ((addr & 0x80) ? 1 : 0); }

static int interval_exp(const usb_dev_t *d, uint8_t binterval)
{
    if (!binterval)
        binterval = 1;
    if (d->speed == 1 || d->speed == 2) {       /* FS/LS: frames -> 2^n microframes */
        int e = 3;
        while (e < 10 && (1 << (e + 1)) <= binterval * 8)
            e++;
        return e;
    }
    int e = binterval - 1;
    return e < 0 ? 0 : e > 15 ? 15 : e;
}

int usb_configure(usb_dev_t *d, uint8_t cfg_value, const usb_ep_t *eps, int n)
{
    int slot = d->slot;
    memset(g_in_ctx, 0, sizeof(g_in_ctx));
    uint32_t *icc = ctx(g_in_ctx, 0);
    uint32_t *sc = ctx(g_in_ctx, 1);
    memcpy(sc, ctx(g_out_ctx[slot], 0), 16);
    sc[3] = 0;                  /* device address / state: output only */
    icc[1] = 1;                 /* add slot context */
    int max_dci = (int)((sc[0] >> 27) & 0x1F);
    for (int i = 0; i < n; i++) {
        int dci = ep_dci(eps[i].addr), in = eps[i].addr & 0x80;
        ring_t *r = g_dev_ring[slot][dci];
        if (!r && !(r = g_dev_ring[slot][dci] = ring_alloc()))
            return -1;
        ring_init(r, r->trb);
        r->ep_addr = eps[i].addr;
        uint32_t type = eps[i].type == 2 ? (in ? 6u : 2u) : (in ? 7u : 3u);
        uint32_t *ec = ctx(g_in_ctx, dci + 1);
        uint32_t esit = (uint32_t)eps[i].mps * (eps[i].burst + 1u);
        if (eps[i].type == 3)
            ec[0] = (uint32_t)interval_exp(d, eps[i].interval) << 16;
        ec[1] = 3u << 1 | type << 3 | (uint32_t)eps[i].burst << 8 | (uint32_t)eps[i].mps << 16;
        uint64_t deq = (uint64_t)(uintptr_t)r->trb | 1;
        ec[2] = (uint32_t)deq;
        ec[3] = (uint32_t)(deq >> 32);
        ec[4] = eps[i].type == 3 ? (esit & 0xFFFF) | esit << 16 : 3072;
        icc[1] |= 1u << dci;
        if (dci > max_dci)
            max_dci = dci;
    }
    sc[0] = (sc[0] & ~(0x1Fu << 27)) | (uint32_t)max_dci << 27;
    int cc = command((uint64_t)(uintptr_t)g_in_ctx, 0, C_TYPE(TRB_CONFIG_EP) | C_SLOT(slot));
    if (cc != CC_SUCCESS)
        return -1;
    return usb_control(d, 0x00, 9, cfg_value, 0, 0, 0, 1000) < 0 ? -1 : 0;
}

void usb_ep_kick(usb_dev_t *d, uint8_t ep)
{
    if (d && d->present && g_dev_ring[d->slot][ep_dci(ep)])
        doorbell(d->slot, (uint32_t)ep_dci(ep));
}

int usb_ep_room(usb_dev_t *d, uint8_t ep)
{
    ring_t *r = d && d->present ? g_dev_ring[d->slot][ep_dci(ep)] : 0;
    return r ? RING_N - 4 - r->outstanding : 0;
}

int usb_submit(usb_dev_t *d, uint8_t ep, void *buf, uint32_t len, int tag)
{
    if (!d || !d->present)
        return -1;
    int dci = ep_dci(ep);
    ring_t *r = g_dev_ring[d->slot][dci];
    uint64_t a = (uint64_t)(uintptr_t)buf;
    /* a TRB buffer may not cross a 64 KiB boundary */
    if (!r || r->outstanding >= RING_N - 4 || !len || len > 65536 ||
        (a >> 16) != ((a + len - 1) >> 16))
        return -1;
    unsigned idx = ring_push(r, a, len, C_TYPE(TRB_NORMAL) | C_IOC | ((ep & 0x80) ? C_ISP : 0));
    r->want[idx] = len;
    r->tag[idx] = tag;
    r->outstanding++;
    doorbell(d->slot, (uint32_t)dci);
    return 0;
}

/* ---- device attach / detach ---- */
static void detach(int slot)
{
    usb_dev_t *d = &g_dev[slot];
    if (!d->present)
        return;
    if (d->drv && d->drv->disconnect)
        d->drv->disconnect(d);
    d->present = 0;
    command(0, 0, C_TYPE(TRB_DISABLE_SLOT) | C_SLOT(slot));
    for (int i = 0; i < 32; i++) {
        ring_free(g_dev_ring[slot][i]);
        g_dev_ring[slot][i] = 0;
    }
    g_dcbaa[slot] = 0;
    memset(d, 0, sizeof(*d));
}

static int slot_on_port(int port)
{
    for (int s = 1; s <= USB_MAX_DEVS; s++)
        if (g_dev[s].present && g_dev[s].port == port)
            return s;
    return 0;
}

static int port_reset(int port)
{
    uint32_t ps = rd32(g_op, PORTSC(port));
    if (g_port_usb3[port]) {
        if (ps & PORT_PED)
            return 0;
        wr32(g_op, PORTSC(port), (ps & PORT_NEUTRAL) | PORT_WPR);
    } else {
        wr32(g_op, PORTSC(port), (ps & PORT_NEUTRAL) | PORT_PR);
    }
    uint64_t end = now_ms() + 500;
    for (;;) {
        ps = rd32(g_op, PORTSC(port));
        if ((ps & PORT_PRC) || (g_port_usb3[port] && (ps & PORT_PED) && !(ps & PORT_PR)))
            break;
        if (now_ms() > end)
            return -1;
        spin_us(1000);
    }
    wr32(g_op, PORTSC(port), (ps & PORT_NEUTRAL) | (ps & PORT_CHANGES));
    usb_delay_ms(20);           /* reset recovery */
    ps = rd32(g_op, PORTSC(port));
    return (ps & PORT_PED) ? 0 : -1;
}

static void attach(int port)
{
    DBG("port %d: connect, portsc %x (%s)\n", port, rd32(g_op, PORTSC(port)),
        g_port_usb3[port] ? "usb3" : "usb2");
    if (port_reset(port)) {
        DBG("port %d: reset failed, portsc %x\n", port, rd32(g_op, PORTSC(port)));
        return;
    }
    uint32_t ps = rd32(g_op, PORTSC(port));
    int speed = (int)((ps >> 10) & 0xF);
    int cc = command(0, 0, C_TYPE(TRB_ENABLE_SLOT));
    if (cc != CC_SUCCESS) {
        DBG("enable slot failed: %d usbsts %x crcr %x evt0 %x/%x/%x cmd0 %x/%x deq %u\n", cc,
            rd32(g_op, USBSTS), rd32(g_op, CRCR), (uint32_t)g_evt[0].p, g_evt[0].s, g_evt[0].c,
            g_cmd_trb[0].c, g_cmd_trb[1].c, g_evt_deq);
        return;
    }
    int slot = g_cmd_slot;
    if (slot < 1 || slot > USB_MAX_DEVS) {
        command(0, 0, C_TYPE(TRB_DISABLE_SLOT) | C_SLOT(slot));
        return;
    }
    usb_dev_t *d = &g_dev[slot];
    memset(d, 0, sizeof(*d));
    d->slot = slot;
    d->port = port;
    d->speed = speed;
    d->mps0 = speed >= 4 ? 512 : speed == 3 ? 64 : 8;
    ring_t *r0 = g_dev_ring[slot][1] = ring_alloc();
    if (!r0) {
        command(0, 0, C_TYPE(TRB_DISABLE_SLOT) | C_SLOT(slot));
        return;
    }
    memset(g_out_ctx[slot], 0, sizeof(g_out_ctx[slot]));
    g_dcbaa[slot] = (uint64_t)(uintptr_t)g_out_ctx[slot];
    memset(g_in_ctx, 0, sizeof(g_in_ctx));
    uint32_t *icc = ctx(g_in_ctx, 0), *sc = ctx(g_in_ctx, 1), *ep0 = ctx(g_in_ctx, 2);
    icc[1] = 3;                 /* slot + EP0 */
    sc[0] = (uint32_t)speed << 20 | 1u << 27;
    sc[1] = (uint32_t)port << 16;
    ep0[1] = 3u << 1 | 4u << 3 | (uint32_t)d->mps0 << 16;
    uint64_t deq = (uint64_t)(uintptr_t)r0->trb | 1;
    ep0[2] = (uint32_t)deq;
    ep0[3] = (uint32_t)(deq >> 32);
    ep0[4] = 8;
    d->present = 1;             /* events for this slot are now accepted */
    cc = command((uint64_t)(uintptr_t)g_in_ctx, 0, C_TYPE(TRB_ADDRESS_DEV) | C_SLOT(slot));
    if (cc != CC_SUCCESS) {
        DBG("slot %d: address device failed: %d\n", slot, cc);
        detach(slot);
        return;
    }
    usb_delay_ms(5);
    uint8_t dd[18];
    if (usb_get_descriptor(d, USB_DT_DEVICE, 0, 0, dd, 8) < 8) {
        DBG("slot %d: GET_DESCRIPTOR failed (code %d)\n", slot, g_ep0_code);
        detach(slot);
        return;
    }
    uint16_t mps = speed >= 4 ? (uint16_t)(1u << dd[7]) : dd[7];
    if (mps && mps != d->mps0) {
        d->mps0 = mps;
        memset(g_in_ctx, 0, sizeof(g_in_ctx));
        ctx(g_in_ctx, 0)[1] = 2;            /* evaluate EP0 */
        ctx(g_in_ctx, 2)[1] = 3u << 1 | 4u << 3 | (uint32_t)mps << 16;
        command((uint64_t)(uintptr_t)g_in_ctx, 0, C_TYPE(TRB_EVAL_CTX) | C_SLOT(slot));
    }
    if (usb_get_descriptor(d, USB_DT_DEVICE, 0, 0, dd, 18) < 18) {
        detach(slot);
        return;
    }
    d->dev_class = dd[4];
    d->dev_sub = dd[5];
    d->dev_proto = dd[6];
    d->vid = (uint16_t)(dd[8] | dd[9] << 8);
    d->pid = (uint16_t)(dd[10] | dd[11] << 8);
    d->num_configs = dd[17];
    DBG("slot %d: %04x:%04x class %02x, %d configs, %d drivers\n", slot, d->vid, d->pid,
        d->dev_class, d->num_configs, g_ndrivers);
    for (int i = 0; i < g_ndrivers && !d->drv; i++)
        if (!g_drivers[i]->probe(d))
            d->drv = g_drivers[i];
}

static void port_changed(int port)
{
    uint32_t ps = rd32(g_op, PORTSC(port));
    wr32(g_op, PORTSC(port), (ps & PORT_NEUTRAL) | (ps & PORT_CHANGES));
    int slot = slot_on_port(port);
    if (!(ps & PORT_CCS)) {
        if (slot)
            detach(slot);
        return;
    }
    if (slot && (ps & PORT_PED) && !(ps & (1u << 17)))
        return;                 /* still the same device */
    if (slot)
        detach(slot);           /* reconnected: a new device (e.g. tethering just enabled) */
    usb_delay_ms(100);          /* debounce */
    if (rd32(g_op, PORTSC(port)) & PORT_CCS)
        attach(port);
}

void usb_poll(void)
{
    if (!g_on || g_in_enum)
        return;
    process_events();
    g_in_enum = 1;
    for (int w = 0; w < 4; w++)
        while (g_port_pending[w]) {
            int b = __builtin_ctzll(g_port_pending[w]);
            g_port_pending[w] &= ~(1ull << b);
            int port = w * 64 + b;
            if (port >= 1 && port <= g_nports)
                port_changed(port);
        }
    /* safety net for missed change events: look at the ports twice a second */
    uint64_t now = now_ms();
    if (now >= g_next_scan) {
        g_next_scan = now + 500;
        for (int p = 1; p <= g_nports; p++) {
            uint32_t ps = rd32(g_op, PORTSC(p));
            int slot = slot_on_port(p);
            if (((ps & PORT_CCS) && !slot) || (!(ps & PORT_CCS) && slot) || (ps & PORT_CHANGES))
                g_port_pending[p / 64] |= 1ull << (p % 64);
        }
    }
    g_in_enum = 0;
}

int usb_active(void) { return g_on; }

void usb_register(const usb_driver_t *drv)
{
    for (int i = 0; i < g_ndrivers; i++)
        if (g_drivers[i] == drv)
            return;
    if (g_ndrivers < (int)(sizeof(g_drivers) / sizeof(g_drivers[0])))
        g_drivers[g_ndrivers++] = drv;
}

void usb_reprobe(void)
{
    if (!g_on || g_in_enum)
        return;
    g_in_enum = 1;
    for (int s = 1; s <= USB_MAX_DEVS; s++) {
        usb_dev_t *d = &g_dev[s];
        for (int i = 0; d->present && !d->drv && i < g_ndrivers; i++)
            if (!g_drivers[i]->probe(d))
                d->drv = g_drivers[i];
    }
    g_in_enum = 0;
}

int usb_ep_recover(usb_dev_t *d, uint8_t ep)
{
    if (!d || !d->present)
        return -1;
    int dci = ep_dci(ep);
    /* Reset Endpoint fails on an endpoint that is not halted; then Stop it */
    ring_t *r = g_dev_ring[d->slot][dci];
    if (!r)
        return -1;
    if (command(0, 0, C_TYPE(TRB_RESET_EP) | C_SLOT(d->slot) | C_EP(dci)) != CC_SUCCESS)
        command(0, 0, C_TYPE(TRB_STOP_EP) | C_SLOT(d->slot) | C_EP(dci));
    command(ring_enq_ptr(r) | (uint64_t)r->pcs, 0, C_TYPE(TRB_SET_DEQ) | C_SLOT(d->slot) | C_EP(dci));
    r->outstanding = 0;
    /* the device side of a stalled bulk endpoint: CLEAR_FEATURE(ENDPOINT_HALT) */
    usb_control(d, 0x02, 1, 0, ep, 0, 0, 500);
    return 0;
}

/* ---- controller bring-up ---- */
static void bios_handoff(void)
{
    uint32_t hcc1 = rd32(g_cap, 0x10);
    uint32_t off = (hcc1 >> 16) * 4;
    for (int guard = 0; off && guard < 64; guard++) {
        uint32_t v = rd32(g_cap, off);
        uint8_t id = (uint8_t)v;
        if (id == 1) {                          /* USB legacy support */
            wr32(g_cap, off, v | (1u << 24));   /* OS owned */
            uint64_t end = now_ms() + 1000;
            while ((rd32(g_cap, off) & (1u << 16)) && now_ms() < end)
                spin_us(1000);
            /* firmware did not let go: take it anyway */
            wr32(g_cap, off, (rd32(g_cap, off) & ~(1u << 16)) | (1u << 24));
            uint32_t ctl = rd32(g_cap, off + 4);
            ctl &= ~((7u << 1) | (0xFFu << 5) | (7u << 17));   /* no SMIs */
            ctl |= 7u << 29;                                    /* clear SMI events */
            wr32(g_cap, off + 4, ctl);
        } else if (id == 2) {                   /* supported protocol: which ports are USB 3 */
            uint32_t d2 = rd32(g_cap, off + 8);
            int major = (int)(v >> 24), first = (int)(d2 & 0xFF), cnt = (int)((d2 >> 8) & 0xFF);
            for (int p = first; p < first + cnt && p < 256; p++)
                g_port_usb3[p] = major >= 3;
        }
        uint32_t next = (v >> 8) & 0xFF;
        off = next ? off + next * 4 : 0;
    }
}

static void intel_route_ports(void)
{
    /* 7/8/9-series PCH + Bay Trail: USB 2 ports belong to EHCI until the
     * xHCI driver switches them (the BIOS only does it for an xHCI-aware OS) */
    static const uint16_t ids[] = { 0x1E31, 0x8C31, 0x9C31, 0x9CB1, 0x8CB1, 0x0F35, 0 };
    if (g_pci.vendor != 0x8086)
        return;
    for (const uint16_t *p = ids; *p; p++)
        if (*p == g_pci.device) {
            pci_write32(&g_pci, 0xD8, pci_read32(&g_pci, 0xDC));   /* USB3_PSSEN = USB3PRM */
            pci_write32(&g_pci, 0xD0, pci_read32(&g_pci, 0xD4));   /* XUSB2PR = XUSB2PRM */
            return;
        }
}

static void find_cb(const pci_dev_t *dv, uint32_t class_rev, void *c)
{
    (void)c;
    if ((class_rev >> 8) == 0x0C0330 && !g_pci.vendor)
        g_pci = *dv;
}

int usb_init(void)
{
    char opt[8];
    g_debug = kcmdline_get("usbdebug", opt, sizeof(opt)) && opt[0] == '1';
    memset(&g_pci, 0, sizeof(g_pci));
    pci_scan(find_cb, 0);
    if (!g_pci.vendor)
        return 0;
    uint64_t base = pci_bar_mem(&g_pci, 0);
    if (!base || page_set_type(base, 0x10000, MEM_UC))
        return 0;
    pci_enable(&g_pci);
    g_cap = (volatile uint8_t *)(uintptr_t)base;
    g_op = g_cap + (rd32(g_cap, 0) & 0xFF);
    g_rt = g_cap + (rd32(g_cap, 0x18) & ~0x1Fu);
    g_db = g_cap + (rd32(g_cap, 0x14) & ~0x3u);
    uint32_t hcs1 = rd32(g_cap, 0x04), hcs2 = rd32(g_cap, 0x08), hcc1 = rd32(g_cap, 0x10);
    g_max_slots = (int)(hcs1 & 0xFF);
    g_nports = (int)(hcs1 >> 24);
    g_csz = (hcc1 & 4) ? 64 : 32;
    if (!(hcc1 & 1) && (uint64_t)(uintptr_t)g_ring_mem > 0xFFFFFFFFull)
        return 0;
    for (int p = 1; p <= g_nports && p < 256; p++)
        g_port_usb3[p] = 0;
    intel_route_ports();
    bios_handoff();

    /* halt, then reset */
    wr32(g_op, USBCMD, rd32(g_op, USBCMD) & ~1u);
    uint64_t end = now_ms() + 100;
    while (!(rd32(g_op, USBSTS) & 1) && now_ms() < end)
        spin_us(100);
    wr32(g_op, USBCMD, 2);
    spin_us(2000);              /* Intel: no register access right after HCRST */
    end = now_ms() + 1000;
    while ((rd32(g_op, USBCMD) & 2) || (rd32(g_op, USBSTS) & (1u << 11))) {
        if (now_ms() > end)
            return 0;
        spin_us(1000);
    }

    int slots = g_max_slots < USB_MAX_DEVS ? g_max_slots : USB_MAX_DEVS;
    wr32(g_op, CONFIG, (rd32(g_op, CONFIG) & ~0xFFu) | (uint32_t)slots);
    memset(g_dcbaa, 0, sizeof(g_dcbaa));
    int nsp = (int)(((hcs2 >> 21) & 0x1F) << 5 | (hcs2 >> 27));
    if (nsp > 256)
        return 0;
    if (nsp) {
        uint32_t pgsz = (rd32(g_op, 0x08) & 0xFFFF) << 12;
        for (int i = 0; i < nsp; i++) {
            void *pg = bump_alloc(pgsz, pgsz);
            if (!pg)
                return 0;
            g_scratch_arr[i] = (uint64_t)(uintptr_t)pg;
        }
        g_dcbaa[0] = (uint64_t)(uintptr_t)g_scratch_arr;
    }
    wr64(g_op, DCBAAP, (uint64_t)(uintptr_t)g_dcbaa);
    ring_init(&g_cmd, g_cmd_trb);
    wr64(g_op, CRCR, (uint64_t)(uintptr_t)g_cmd_trb | 1);
    memset(g_evt, 0, sizeof(g_evt));
    g_erst[0].addr = (uint64_t)(uintptr_t)g_evt;
    g_erst[0].size = EVT_N;
    g_evt_deq = 0;
    g_evt_ccs = 1;
    wr32(g_rt, 0x20 + 0x08, 1);                                  /* ERSTSZ */
    wr64(g_rt, 0x20 + 0x18, (uint64_t)(uintptr_t)g_evt);         /* ERDP */
    wr64(g_rt, 0x20 + 0x10, (uint64_t)(uintptr_t)g_erst);        /* ERSTBA */
    wr32(g_rt, 0x20 + 0x00, 1);                                  /* IMAN: clear IP, IE off */
    wr32(g_op, USBSTS, 0x41C);                                   /* clear stale status */
    wr32(g_op, USBCMD, 1);                                       /* run, no interrupts */
    end = now_ms() + 100;
    while ((rd32(g_op, USBSTS) & 1) && now_ms() < end)
        spin_us(100);
    if (rd32(g_op, USBSTS) & 1)
        return 0;
    g_on = 1;
    DBG("xHCI %04x:%04x up: %d ports, %d slots, csz %d, scratchpad %d\n", g_pci.vendor,
        g_pci.device, g_nports, g_max_slots, g_csz, nsp);
    if (hcc1 & 8) {             /* port power control */
        for (int p = 1; p <= g_nports; p++) {
            uint32_t ps = rd32(g_op, PORTSC(p));
            if (!(ps & PORT_PP))
                wr32(g_op, PORTSC(p), (ps & PORT_NEUTRAL) | PORT_PP);
        }
    }
    /* devices re-connect after the reset (and after the EHCI -> xHCI switch) */
    usb_delay_ms(300);
    for (int p = 1; p <= g_nports; p++)
        g_port_pending[p / 64] |= 1ull << (p % 64);
    g_next_scan = 0;
    usb_poll();
    return 1;
}

static const char *speed_name(int s)
{
    switch (s) {
    case 1: return "full";
    case 2: return "low";
    case 3: return "high";
    case 4: return "super";
    case 5: return "super+";
    default: return "?";
    }
}

void usb_info(void)
{
    if (!g_on) {
        kprintf("  usb      no xHCI controller in use\n");
        return;
    }
    kprintf("  usb      xHCI %04x:%04x at %02x:%02x.%d, %d ports, %d slots\n", g_pci.vendor,
            g_pci.device, g_pci.bus, g_pci.dev, g_pci.fn, g_nports, g_max_slots);
    int any = 0;
    for (int s = 1; s <= USB_MAX_DEVS; s++) {
        usb_dev_t *d = &g_dev[s];
        if (!d->present)
            continue;
        any = 1;
        kprintf("    port %d: %04x:%04x class %02x, %s speed, %s\n", d->port, d->vid, d->pid,
                d->dev_class, speed_name(d->speed), d->drv ? d->drv->name : "no driver");
    }
    if (!any)
        kprintf("    no devices\n");
}
