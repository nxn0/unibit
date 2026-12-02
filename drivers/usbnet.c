/* drivers/usbnet.c - USB tethering: a phone (or USB Ethernet gadget) as the
 * network interface. Three framings, chosen per device:
 *   CDC-ECM   plain Ethernet frames over bulk (Linux gadgets, many dongles)
 *   CDC-NCM   frames packed into NTB16 blocks (newer Android, Pixels)
 *   RNDIS     Microsoft's encapsulation (Android "USB tethering" default)
 * The phone runs DHCP for us, so once configured the stack works unchanged.
 * Received transfers can carry several frames (RNDIS, NCM); they are parsed
 * out of the completed buffer one nic_recv() at a time.
 */
#include "usb.h"
#include "nic.h"
#include "../kernel/lib.h"
#include "../arch/x86_64/cpu.h"

extern const char *kcmdline_get(const char *key, char *out, int max);

static int g_debug;
#define DBG(...) do { if (g_debug) kprintf("  [usbnet] " __VA_ARGS__); } while (0)

enum { P_NONE, P_ECM, P_NCM, P_RNDIS };
static const char *const g_pname[] = { "", "CDC-ECM", "CDC-NCM", "RNDIS" };

#define NRXB 8
#define RXSZ 16384
#define NTXB 8
#define TXSZ 2048

static uint8_t g_rx[NRXB][RXSZ] __attribute__((aligned(16384)));
static uint8_t g_tx[NTXB][TXSZ] __attribute__((aligned(4096)));
static uint8_t g_cfg[4096];

static struct {
    usb_dev_t *dev;
    int proto, up;
    uint8_t comm_if, data_if, data_alt, cfg_value;
    uint8_t ep_in, ep_out;
    uint16_t mps_in, mps_out;
    uint8_t burst_in, burst_out;
    uint8_t mac_idx;
    uint8_t mac[6];
    /* NCM transmit alignment */
    uint16_t ndp_div, ndp_rem, ndp_align;
    uint16_t seq;
    /* receive: completed buffers in order, and the one being parsed */
    int ready[NRXB], ready_len[NRXB], nready;
    int cur, cur_len, cur_off;
    uint16_t dg_off[64], dg_len[64];
    int ndg, dgi;
    int rx_error;
    uint8_t tx_busy[NTXB];
    uint32_t reqid;
} g;

static inline uint16_t le16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
static inline uint32_t le32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static inline void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static inline void put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

/* ---- descriptor parsing ---- */
typedef struct {
    int proto;
    uint8_t cfg_value, comm_if, data_if, data_alt, mac_idx;
    usb_ep_t in, out;
} match_t;

static int comm_kind(uint8_t c, uint8_t s, uint8_t p)
{
    if (c == 0x02 && s == 0x06)
        return P_ECM;
    if (c == 0x02 && s == 0x0D)
        return P_NCM;
    if ((c == 0x02 && s == 0x02 && p == 0xFF) || (c == 0xE0 && s == 0x01 && p == 0x03) ||
        (c == 0xEF && s == 0x04 && p == 0x01) || (c == 0xEF && s == 0x01 && p == 0x01))
        return P_RNDIS;
    return P_NONE;
}

/* look through one configuration descriptor for a supported function */
static int parse_config(const uint8_t *b, int n, match_t *m)
{
    memset(m, 0, sizeof(*m));
    m->cfg_value = b[5];
    int cur_if = -1, cur_alt = 0, cur_cls = 0, kind = P_NONE, want_data = -1;
    usb_ep_t in = { 0 }, out = { 0 };
    for (int o = 0; o + 2 <= n && b[o] >= 2 && o + b[o] <= n; o += b[o]) {
        const uint8_t *d = b + o;
        if (d[1] == USB_DT_INTERFACE && d[0] >= 9) {
            /* finishing a data interface with both bulk endpoints? */
            if (kind && cur_if == want_data && in.addr && out.addr)
                break;
            cur_if = d[2];
            cur_alt = d[3];
            cur_cls = d[5];
            in.addr = out.addr = 0;
            int k = comm_kind(d[5], d[6], d[7]);
            if (k && !kind) {
                kind = k;
                m->comm_if = (uint8_t)cur_if;
                want_data = cur_if + 1;     /* default; a CDC union descriptor overrides */
            }
        } else if (d[1] == USB_DT_CS_INTERFACE && d[0] >= 5 && kind && cur_if == m->comm_if) {
            if (d[2] == 0x06)               /* union: master, slave */
                want_data = d[4];
            else if (d[2] == 0x0F && d[0] >= 4) /* Ethernet networking: iMACAddress */
                m->mac_idx = d[3];
        } else if (d[1] == USB_DT_ENDPOINT && d[0] >= 7 && kind && cur_if == want_data &&
                   cur_cls == 0x0A && (d[3] & 3) == 2) {
            usb_ep_t *e = (d[2] & 0x80) ? &in : &out;
            e->addr = d[2];
            e->type = 2;
            e->mps = (uint16_t)(le16(d + 4) & 0x7FF);
            e->burst = 0;
            if (o + d[0] + 3 <= n && b[o + d[0] + 1] == USB_DT_SS_EP_COMP)
                e->burst = b[o + d[0] + 2];
            m->data_if = (uint8_t)cur_if;
            m->data_alt = (uint8_t)cur_alt;
        }
    }
    if (!kind || !in.addr || !out.addr)
        return P_NONE;
    m->proto = kind;
    m->in = in;
    m->out = out;
    return kind;
}

/* ---- RNDIS control channel ---- */
static int rndis_cmd(uint8_t *msg, uint32_t len, uint32_t want_type, uint8_t *resp, int cap)
{
    uint32_t id = le32(msg + 8);
    int rc = usb_control(g.dev, 0x21, 0x00, 0, g.comm_if, msg, (uint16_t)len, 1000);
    if (rc < 0) {
        DBG("SEND_ENCAPSULATED_COMMAND failed\n");
        return -1;
    }
    for (int tries = 0; tries < 100; tries++) {
        int n = usb_control(g.dev, 0xA1, 0x01, 0, g.comm_if, resp, (uint16_t)cap, 1000);
        if (tries < 3)
            DBG("GET_ENCAPSULATED_RESPONSE -> %d, type %x\n", n, n >= 4 ? le32(resp) : 0);
        if (n >= 16 && le32(resp) == want_type && le32(resp + 8) == id)
            return n;
        usb_delay_ms(10);
    }
    return -1;
}

static int rndis_init(void)
{
    uint8_t msg[64], resp[1025];
    memset(msg, 0, sizeof(msg));
    put32(msg, 2);                  /* INITIALIZE */
    put32(msg + 4, 24);
    put32(msg + 8, ++g.reqid);
    put32(msg + 12, 1);
    put32(msg + 16, 0);
    put32(msg + 20, RXSZ);          /* max transfer the device may send us */
    int n = rndis_cmd(msg, 24, 0x80000002u, resp, sizeof(resp));
    DBG("rndis INITIALIZE -> %d bytes, status %x\n", n, n >= 16 ? le32(resp + 12) : 0);
    if (n < 16 || le32(resp + 12) != 0)
        return -1;
    /* QUERY OID_802_3_PERMANENT_ADDRESS, with a 48-byte (zero) information
     * buffer as Linux sends: devices reject an offset that points past the end */
    uint8_t q[28 + 48];
    memset(q, 0, sizeof(q));
    put32(q, 4);
    put32(q + 4, sizeof(q));
    put32(q + 8, ++g.reqid);
    put32(q + 12, 0x01010101);
    put32(q + 16, 48);
    put32(q + 20, 20);
    n = rndis_cmd(q, sizeof(q), 0x80000004u, resp, sizeof(resp));
    DBG("rndis QUERY mac -> %d bytes, status %x\n", n, n >= 16 ? le32(resp + 12) : 0);
    if (n < 24 || le32(resp + 12) != 0)
        return -1;
    uint32_t blen = le32(resp + 16), boff = le32(resp + 20) + 8;
    if (blen < 6 || boff + 6 > (uint32_t)n)
        return -1;
    memcpy(g.mac, resp + boff, 6);
    memset(msg, 0, sizeof(msg));
    put32(msg, 5);                  /* SET OID_GEN_CURRENT_PACKET_FILTER */
    put32(msg + 4, 32);
    put32(msg + 8, ++g.reqid);
    put32(msg + 12, 0x0001010E);
    put32(msg + 16, 4);
    put32(msg + 20, 20);
    put32(msg + 28, 0x01 | 0x04 | 0x08 | 0x20);    /* directed, all-multicast, broadcast, promiscuous */
    n = rndis_cmd(msg, 32, 0x80000005u, resp, sizeof(resp));
    return n >= 16 && le32(resp + 12) == 0 ? 0 : -1;
}

/* ---- CDC (ECM / NCM) setup ---- */
static int hexval(int c)
{
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
                                          : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

static int read_mac_string(void)
{
    uint8_t s[64];
    if (!g.mac_idx)
        return -1;
    int n = usb_get_descriptor(g.dev, USB_DT_STRING, g.mac_idx, 0x0409, s, sizeof(s));
    if (n < 2 + 24)
        return -1;
    for (int i = 0; i < 6; i++) {
        int h = hexval(s[2 + 4 * i]), l = hexval(s[2 + 4 * i + 2]);
        if (h < 0 || l < 0)
            return -1;
        g.mac[i] = (uint8_t)(h << 4 | l);
    }
    return 0;
}

static int cdc_init(void)
{
    if (read_mac_string()) {
        /* no usable iMACAddress: a locally administered one */
        uint8_t m[6] = { 0x02, 0x55, 0x4E, 0x49, (uint8_t)g.dev->pid, (uint8_t)g.dev->vid };
        memcpy(g.mac, m, 6);
    }
    if (g.proto == P_NCM) {
        uint8_t p[28];
        g.ndp_div = 4;
        g.ndp_rem = 0;
        g.ndp_align = 4;
        if (usb_control(g.dev, 0xA1, 0x80, 0, g.comm_if, p, 28, 1000) >= 28) {   /* GET_NTB_PARAMETERS */
            uint32_t in_max = le32(p + 4);
            g.ndp_div = le16(p + 20) ? le16(p + 20) : 4;
            g.ndp_rem = le16(p + 22);
            g.ndp_align = le16(p + 24) >= 4 ? le16(p + 24) : 4;
            if (in_max > RXSZ) {
                uint8_t sz[4];
                put32(sz, RXSZ);
                usb_control(g.dev, 0x21, 0x86, 0, g.comm_if, sz, 4, 1000);     /* SET_NTB_INPUT_SIZE */
            }
        }
    }
    /* data interface: alt 0 (no traffic) resets it, the alt with endpoints starts it */
    usb_set_interface(g.dev, g.data_if, 0);
    if (g.data_alt && usb_set_interface(g.dev, g.data_if, g.data_alt))
        return -1;
    /* directed + broadcast + all-multicast; some devices stall this: harmless */
    usb_control(g.dev, 0x21, 0x43, 0x0E, g.comm_if, 0, 0, 1000);
    return 0;
}

/* ---- usb driver ---- */
static void rx_submit(int i)
{
    usb_submit(g.dev, g.ep_in, g_rx[i], RXSZ, i);
}

static int un_probe(usb_dev_t *d)
{
    if (g.dev)
        return -1;              /* one tethered device at a time */
    char opt[16];
    g_debug = kcmdline_get("usbdebug", opt, sizeof(opt)) && opt[0] == '1';
    int prefer = 0;
    if (kcmdline_get("usbnet", opt, sizeof(opt)))
        prefer = !strcmp(opt, "rndis") ? P_RNDIS : !strcmp(opt, "ncm") ? P_NCM : !strcmp(opt, "ecm") ? P_ECM : 0;
    match_t best = { 0 }, m;
    int nc = d->num_configs ? d->num_configs : 1;
    for (int i = 0; i < nc && i < 4; i++) {
        int n = usb_get_config(d, i, g_cfg, sizeof(g_cfg));
        if (n < 9 || !parse_config(g_cfg, n, &m)) {
            DBG("config %d (%d bytes): nothing usable\n", i, n);
            continue;
        }
        DBG("config %d: %s, value %d, comm if %d, data if %d alt %d, in %02x out %02x mps %d\n", i,
            g_pname[m.proto], m.cfg_value, m.comm_if, m.data_if, m.data_alt, m.in.addr, m.out.addr,
            m.out.mps);
        /* ECM is simplest, then NCM, then RNDIS, unless the cmdline says otherwise */
        int score = m.proto == prefer ? 10 : m.proto == P_ECM ? 3 : m.proto == P_NCM ? 2 : 1;
        int bscore = !best.proto ? 0 : best.proto == prefer ? 10 : best.proto == P_ECM ? 3
                                                              : best.proto == P_NCM ? 2 : 1;
        if (score > bscore)
            best = m;
    }
    if (!best.proto)
        return -1;
    memset(&g, 0, sizeof(g));
    g.dev = d;
    g.proto = best.proto;
    g.cfg_value = best.cfg_value;
    g.comm_if = best.comm_if;
    g.data_if = best.data_if;
    g.data_alt = best.data_alt;
    g.mac_idx = best.mac_idx;
    g.ep_in = best.in.addr;
    g.ep_out = best.out.addr;
    g.mps_in = best.in.mps;
    g.mps_out = best.out.mps ? best.out.mps : 512;
    usb_ep_t eps[2] = { best.in, best.out };
    if (usb_configure(d, best.cfg_value, eps, 2)) {
        DBG("configure failed\n");
        goto fail;
    }
    if ((g.proto == P_RNDIS ? rndis_init() : cdc_init())) {
        DBG("%s init failed\n", g_pname[g.proto]);
        goto fail;
    }
    g.cur = -1;
    for (int i = 0; i < NRXB; i++)
        rx_submit(i);
    g.up = 1;
    return 0;
fail:
    memset(&g, 0, sizeof(g));
    return -1;
}

static void un_disconnect(usb_dev_t *d)
{
    if (g.dev == d)
        memset(&g, 0, sizeof(g));
}

static void un_complete(usb_dev_t *d, uint8_t ep, int tag, int code, uint32_t len)
{
    if (d != g.dev)
        return;
    if (ep == g.ep_out) {
        if (tag >= 0 && tag < NTXB)
            g.tx_busy[tag] = 0;
        return;
    }
    if (ep != g.ep_in || tag < 0 || tag >= NRXB)
        return;
    if (code != 1 && code != 13) {
        g.rx_error = 1;         /* recovered from nic_recv, outside event processing */
        return;
    }
    if (g.nready >= NRXB)
        return;
    g.ready[g.nready] = tag;
    g.ready_len[g.nready++] = (int)len;
}

static const usb_driver_t g_usbnet_drv = { "usb-net", un_probe, un_disconnect, un_complete };

/* ---- NIC interface ---- */
static void un_info(uint8_t mac[6], char *desc, size_t cap)
{
    if (g.up) {
        memcpy(mac, g.mac, 6);
        k_snprintf(desc, cap, "USB tethering, %s (%04x:%04x)", g_pname[g.proto], g.dev->vid,
                   g.dev->pid);
    } else {
        memset(mac, 0, 6);
        k_snprintf(desc, cap, "USB tethering (no phone yet)");
    }
}

static int un_init(uint8_t mac[6], char *desc, size_t cap)
{
    if (!usb_active())
        return -1;
    usb_register(&g_usbnet_drv);
    /* devices found during usb_init() were offered before we registered */
    usb_reprobe();
    un_info(mac, desc, cap);
    return 0;
}

static int un_link_up(void)
{
    usb_poll();
    return g.up;
}

static int un_send(const void *frame, size_t len)
{
    if (!g.up || len > 1514)
        return -1;
    int b = -1;
    for (int spin = 0; spin < 2000 && b < 0; spin++) {
        for (int i = 0; i < NTXB; i++)
            if (!g.tx_busy[i]) {
                b = i;
                break;
            }
        if (b < 0) {
            usb_poll();
            if (!g.up)
                return -1;
        }
    }
    if (b < 0) {
        g_nic_stats.tx_busy++;
        return -1;
    }
    uint8_t *o = g_tx[b];
    size_t n;
    if (g.proto == P_ECM) {
        memcpy(o, frame, len);
        n = len;
    } else if (g.proto == P_RNDIS) {
        memset(o, 0, 44);
        put32(o, 1);                        /* PACKET_MSG */
        put32(o + 4, (uint32_t)(44 + len));
        put32(o + 8, 36);                   /* data offset, from byte 8 */
        put32(o + 12, (uint32_t)len);
        memcpy(o + 44, frame, len);
        n = 44 + len;
    } else {                                /* NCM: one datagram per NTB16 */
        size_t ndp = (12 + g.ndp_align - 1) / g.ndp_align * g.ndp_align;
        size_t dg = ndp + 16;
        while (dg % g.ndp_div != g.ndp_rem % g.ndp_div)
            dg++;
        if (dg + len > TXSZ)
            return -1;
        memset(o, 0, dg);
        put32(o, 0x484D434E);               /* "NCMH" */
        put16(o + 4, 12);
        put16(o + 6, g.seq++);
        put16(o + 10, (uint16_t)ndp);
        put32(o + ndp, 0x304D434E);         /* "NCM0" */
        put16(o + ndp + 4, 16);
        put16(o + ndp + 8, (uint16_t)dg);
        put16(o + ndp + 10, (uint16_t)len);
        memcpy(o + dg, frame, len);
        n = dg + len;
        if (n % g.mps_out == 0)
            o[n++] = 0;
        put16(o + 8, (uint16_t)n);          /* block length */
    }
    /* a transfer that is a multiple of wMaxPacketSize needs a short packet to
     * end it; one byte of padding does that (what Linux usbnet does too) */
    if (n % g.mps_out == 0)
        o[n++] = 0;
    g.tx_busy[b] = 1;
    if (usb_submit(g.dev, g.ep_out, o, (uint32_t)n, b)) {
        g.tx_busy[b] = 0;
        return -1;
    }
    return 0;
}

/* split a completed NCM block into its datagrams */
static void ncm_index(const uint8_t *b, int n)
{
    g.ndg = g.dgi = 0;
    if (n < 12 || le32(b) != 0x484D434E)
        return;
    int ndp = le16(b + 10);
    for (int guard = 0; ndp && guard < 8; guard++) {
        if (ndp + 8 > n)
            return;
        uint32_t sig = le32(b + ndp);
        if (sig != 0x304D434E && sig != 0x314D434E)
            return;
        int nl = le16(b + ndp + 4);
        for (int e = ndp + 8; e + 4 <= ndp + nl && e + 4 <= n && g.ndg < 64; e += 4) {
            uint16_t off = le16(b + e), len = le16(b + e + 2);
            if (!off || !len)
                break;
            if (off + len <= n) {
                g.dg_off[g.ndg] = off;
                g.dg_len[g.ndg++] = len;
            }
        }
        ndp = le16(b + ndp + 6);
    }
}

static size_t un_recv(void *buf, size_t cap)
{
    static uint64_t next_kick;
    usb_poll();
    if (!g.up)
        return 0;
    uint64_t now = rdtsc();
    if (now >= next_kick) {
        next_kick = now + g_tsc_hz / 1000;
        usb_ep_kick(g.dev, g.ep_in);
    }
    if (g.rx_error) {
        /* a failed receive halts the endpoint: reset it, drop what was
         * queued, and give the device every buffer again */
        g.rx_error = 0;
        g_nic_stats.rx_dropped++;
        usb_ep_recover(g.dev, g.ep_in);
        g.nready = 0;
        g.cur = -1;
        for (int i = 0; i < NRXB; i++)
            if (usb_submit(g.dev, g.ep_in, g_rx[i], RXSZ, i))
                break;
        return 0;
    }
    for (;;) {
        if (g.cur < 0) {
            if (!g.nready)
                return 0;
            g.cur = g.ready[0];
            g.cur_len = g.ready_len[0];
            g.nready--;
            memmove(g.ready, g.ready + 1, sizeof(int) * (size_t)g.nready);
            memmove(g.ready_len, g.ready_len + 1, sizeof(int) * (size_t)g.nready);
            g.cur_off = 0;
            if (g.cur_len < 0)
                g.cur_len = 0;
            if (g.proto == P_NCM)
                ncm_index(g_rx[g.cur], g.cur_len);
        }
        const uint8_t *b = g_rx[g.cur];
        size_t got = 0;
        int more = 0;
        if (g.proto == P_ECM) {
            if (g.cur_off == 0 && g.cur_len >= 14 && (size_t)g.cur_len <= cap) {
                memcpy(buf, b, (size_t)g.cur_len);
                got = (size_t)g.cur_len;
            }
        } else if (g.proto == P_RNDIS) {
            int o = g.cur_off;
            if (o + 44 <= g.cur_len && le32(b + o) == 1) {
                uint32_t ml = le32(b + o + 4), doff = le32(b + o + 8) + 8, dl = le32(b + o + 12);
                if (ml >= 44 && (uint64_t)o + ml <= (uint64_t)g.cur_len && doff + dl <= ml) {
                    if (dl >= 14 && dl <= cap) {
                        memcpy(buf, b + o + doff, dl);
                        got = dl;
                    }
                    g.cur_off = o + (int)ml;
                    more = 1;
                }
            }
        } else if (g.dgi < g.ndg) {
            size_t l = g.dg_len[g.dgi];
            if (l >= 14 && l <= cap) {
                memcpy(buf, b + g.dg_off[g.dgi], l);
                got = l;
            }
            g.dgi++;
            more = 1;
        }
        int finished = g.proto == P_ECM ? 1
                     : g.proto == P_RNDIS ? (!more || g.cur_off + 44 > g.cur_len)
                                          : g.dgi >= g.ndg;
        if (finished) {         /* buffer done: hand it back to the device */
            int done = g.cur;
            g.cur = -1;
            rx_submit(done);
        }
        if (got)
            return got;
    }
}

const nic_driver_t nic_usbnet = { "usb-net", un_init, un_link_up, un_send, un_recv, un_info };
