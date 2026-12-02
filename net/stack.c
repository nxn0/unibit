/* net/stack.c - polled IPv4 stack for the unikernel and the netapi.h glue.
 *
 *   Ethernet II, ARP (16-entry cache), IPv4 (no fragment reassembly; DF set),
 *   ICMP echo, UDP, DHCP client, DNS A-record resolver, TCP client:
 *   SYN/MSS, in-order receive into a 64 KiB window, go-back-N retransmission
 *   with exponential backoff, FIN/RST handling, RST for stray segments.
 *
 * Everything runs on the boot CPU from whoever is waiting (netp_recv,
 * netp_connect, dns_resolve, ...) calling net_poll(). */
#include "stack.h"
#include "netapi.h"
#include "crypto.h"
#include "../drivers/nic.h"
#include "../drivers/usb.h"
#include "../kernel/lib.h"
#include "../kernel/console.h"
#include "../arch/x86_64/cpu.h"

const char *kcmdline_get(const char *key, char *out, int max);

netcfg_t g_net;

/* ------------------------------------------------------------- helpers */
static inline uint16_t rd16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }
static inline uint32_t rd32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static inline void wr16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)v;
}
static inline void wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}
static inline int32_t seqdiff(uint32_t a, uint32_t b) { return (int32_t)(a - b); }

static uint32_t csum_add(uint32_t sum, const uint8_t *p, size_t n)
{
    for (; n > 1; p += 2, n -= 2)
        sum += (uint32_t)((p[0] << 8) | p[1]);
    if (n)
        sum += (uint32_t)(p[0] << 8);
    return sum;
}
static uint16_t csum_fold(uint32_t sum)
{
    while (sum >> 16)
        sum = (sum & 0xFFFF) + (sum >> 16);
    return (uint16_t)~sum;
}

uint64_t netp_ms(void) { return g_tsc_hz ? rdtsc() / (g_tsc_hz / 1000) : 0; }

void ip_to_str(uint32_t ip, char out[16])
{
    k_snprintf(out, 16, "%u.%u.%u.%u", ip >> 24, (ip >> 16) & 255, (ip >> 8) & 255, ip & 255);
}

static int parse_ip(const char *s, uint32_t *ip)
{
    uint32_t v = 0;
    for (int part = 0; part < 4; part++) {
        if (*s < '0' || *s > '9')
            return 0;
        uint32_t o = 0;
        int digits = 0;
        while (*s >= '0' && *s <= '9' && digits < 4) {
            o = o * 10 + (uint32_t)(*s++ - '0');
            digits++;
        }
        if (o > 255 || digits > 3)
            return 0;
        v = (v << 8) | o;
        if (part < 3 && *s++ != '.')
            return 0;
    }
    if (*s && *s != '/')
        return 0;
    *ip = v;
    return 1;
}

/* ------------------------------------------------------------ entropy */
static uint8_t g_pool[32];
static uint64_t g_pool_ctr;
static int g_rdrand;

static int rdrand64(uint64_t *v)
{
    unsigned char ok;
    for (int i = 0; i < 10; i++) {
        __asm__ volatile("rdrand %0; setc %1" : "=r"(*v), "=qm"(ok));
        if (ok)
            return 1;
    }
    return 0;
}

static void pool_stir(void)
{
    sha256_ctx c;
    uint64_t v[6];
    v[0] = rdtsc();
    v[1] = g_pool_ctr++;
    v[2] = v[3] = v[4] = v[5] = 0;
    if (g_rdrand)
        for (int i = 2; i < 6; i++)
            rdrand64(&v[i]);
    sha256_init(&c);
    sha256_update(&c, g_pool, 32);
    sha256_update(&c, v, sizeof(v));
    sha256_final(&c, g_pool);
}

void netp_random(void *p, size_t n)
{
    uint8_t *o = p, blk[32];
    while (n) {
        pool_stir();
        sha256_ctx c;      /* output = H(pool || "out"), pool never leaves */
        sha256_init(&c);
        sha256_update(&c, g_pool, 32);
        sha256_update(&c, "out", 3);
        sha256_final(&c, blk);
        size_t k = n < 32 ? n : 32;
        memcpy(o, blk, k);
        o += k;
        n -= k;
    }
}

static void entropy_init(void)
{
    uint32_t a, b, c, d;
    cpuid(1, 0, &a, &b, &c, &d);
    g_rdrand = (c >> 30) & 1;
    /* TSC jitter from timing a few hundred PIT-free busy loops */
    for (int i = 0; i < 256; i++) {
        uint64_t t0 = rdtsc();
        for (volatile int k = 0; k < (i & 31) + 16; k++)
            ;
        g_pool[i & 31] ^= (uint8_t)(rdtsc() - t0);
        if ((i & 31) == 31)
            pool_stir();
    }
}

static uint32_t rand32(void)
{
    uint32_t v;
    netp_random(&v, 4);
    return v;
}

/* ----------------------------------------------------------- Ethernet */
#define ETH_IP 0x0800
#define ETH_ARP 0x0806
static const uint8_t BCAST[6] = { 0xff, 0xff, 0xff, 0xff, 0xff, 0xff };
static uint8_t g_tx[1600];      /* frame under construction */
static uint8_t g_rxf[2048];     /* frame being processed */

/* netloss=N on the command line drops ~1/N frames each way (tests TCP recovery) */
static uint32_t g_loss;
static uint64_t g_loss_rng = 0x9E3779B97F4A7C15ull;
static int lose(void)
{
    if (!g_loss)
        return 0;
    g_loss_rng ^= g_loss_rng << 13;
    g_loss_rng ^= g_loss_rng >> 7;
    g_loss_rng ^= g_loss_rng << 17;
    return g_loss_rng % g_loss == 0;
}

static int eth_send(const uint8_t dst[6], uint16_t type, size_t payload_len)
{
    if (lose())
        return 0;
    memcpy(g_tx, dst, 6);
    memcpy(g_tx + 6, g_net.mac, 6);
    wr16(g_tx + 12, type);
    return nic_send(g_tx, 14 + payload_len);
}

/* ---------------------------------------------------------------- ARP */
typedef struct {
    uint32_t ip;
    uint8_t mac[6];
    uint64_t t;
} arp_entry_t;
static arp_entry_t g_arp[16];

static void arp_store(uint32_t ip, const uint8_t mac[6])
{
    int slot = 0;
    for (int i = 0; i < 16; i++) {
        if (g_arp[i].ip == ip) {
            slot = i;
            break;
        }
        if (g_arp[i].t < g_arp[slot].t)
            slot = i;
    }
    g_arp[slot].ip = ip;
    memcpy(g_arp[slot].mac, mac, 6);
    g_arp[slot].t = netp_ms() | 1;
}

static void arp_send(uint16_t op, const uint8_t tmac[6], uint32_t tip, const uint8_t dst[6])
{
    uint8_t *a = g_tx + 14;
    wr16(a, 1);             /* Ethernet */
    wr16(a + 2, ETH_IP);
    a[4] = 6;
    a[5] = 4;
    wr16(a + 6, op);
    memcpy(a + 8, g_net.mac, 6);
    wr32(a + 14, g_net.ip);
    memcpy(a + 18, tmac, 6);
    wr32(a + 24, tip);
    eth_send(dst, ETH_ARP, 28);
}

static void arp_rx(const uint8_t *a, size_t n)
{
    if (n < 28 || rd16(a) != 1 || rd16(a + 2) != ETH_IP)
        return;
    uint32_t sip = rd32(a + 14), tip = rd32(a + 24);
    if (sip)
        arp_store(sip, a + 8);
    if (rd16(a + 6) == 1 && g_net.ip && tip == g_net.ip)
        arp_send(2, a + 8, sip, a + 8);
}

static int arp_resolve(uint32_t ip, uint8_t mac[6], uint64_t deadline)
{
    if (ip == 0xFFFFFFFF || (g_net.mask && (ip | g_net.mask) == 0xFFFFFFFF)) {
        memcpy(mac, BCAST, 6);
        return 0;
    }
    uint32_t hop = (g_net.mask && ((ip ^ g_net.ip) & g_net.mask) == 0) ? ip : g_net.gw;
    uint64_t next_req = 0;
    for (;;) {
        for (int i = 0; i < 16; i++)
            if (g_arp[i].t && g_arp[i].ip == hop) {
                memcpy(mac, g_arp[i].mac, 6);
                return 0;
            }
        uint64_t now = netp_ms();
        if (now >= deadline)
            return NET_ERR_CONNECT;
        if (now >= next_req) {
            arp_send(1, (const uint8_t[6]){ 0 }, hop, BCAST);
            next_req = now + 300;
        }
        net_poll();
    }
}

/* --------------------------------------------------------------- IPv4 */
#define IP_ICMP 1
#define IP_TCP 6
#define IP_UDP 17
static uint16_t g_ip_id;

/* payload must already be at g_tx + 34 */
static int ip_send(uint32_t dst, uint8_t proto, size_t len, int timeout_ms)
{
    uint8_t mac[6];
    /* ARP may reuse g_tx: stash the payload */
    static uint8_t save[1500];
    if (len > 1480)
        return NET_ERR_PROTO;
    memcpy(save, g_tx + 34, len);
    if (arp_resolve(dst, mac, netp_ms() + (uint64_t)timeout_ms))
        return NET_ERR_CONNECT;
    memcpy(g_tx + 34, save, len);
    uint8_t *h = g_tx + 14;
    h[0] = 0x45;
    h[1] = 0;
    wr16(h + 2, (uint16_t)(20 + len));
    wr16(h + 4, g_ip_id++);
    wr16(h + 6, 0x4000);    /* DF */
    h[8] = 64;
    h[9] = proto;
    wr16(h + 10, 0);
    wr32(h + 12, g_net.ip);
    wr32(h + 16, dst);
    wr16(h + 10, csum_fold(csum_add(0, h, 20)));
    return eth_send(mac, ETH_IP, 20 + len) ? NET_ERR_DOWN : 0;
}

static uint16_t l4_csum(uint32_t src, uint32_t dst, uint8_t proto, const uint8_t *p, size_t n)
{
    uint8_t ph[12];
    wr32(ph, src);
    wr32(ph + 4, dst);
    ph[8] = 0;
    ph[9] = proto;
    wr16(ph + 10, (uint16_t)n);
    return csum_fold(csum_add(csum_add(0, ph, 12), p, n));
}

/* --------------------------------------------------------------- ICMP */
static volatile uint16_t g_ping_seq_rx;
static uint16_t g_ping_id;

static void icmp_rx(uint32_t src, const uint8_t *p, size_t n)
{
    if (n < 8 || csum_fold(csum_add(0, p, n)) != 0)
        return;
    if (p[0] == 8) {            /* echo request -> reply */
        if (n > 1400)
            return;
        memcpy(g_tx + 34, p, n);
        g_tx[34] = 0;
        wr16(g_tx + 36, 0);
        wr16(g_tx + 36, csum_fold(csum_add(0, g_tx + 34, n)));
        ip_send(src, IP_ICMP, n, 100);
    } else if (p[0] == 0 && rd16(p + 4) == g_ping_id) {
        g_ping_seq_rx = rd16(p + 6);
    }
}

/* ---------------------------------------------------------------- UDP */
typedef struct {
    uint16_t port;
    int ready;
    uint32_t src;
    uint16_t sport;
    uint16_t len;
    uint8_t data[1500];
} udp_box_t;
static udp_box_t g_udp[2];      /* [0] DHCP client, [1] DNS */

static void udp_rx(uint32_t src, uint32_t dst, const uint8_t *p, size_t n)
{
    if (n < 8)
        return;
    uint16_t ulen = rd16(p + 4);
    if (ulen < 8 || ulen > n)
        return;
    if (rd16(p + 6) && l4_csum(src, dst, IP_UDP, p, ulen) != 0)
        return;
    uint16_t dport = rd16(p + 2);
    for (int i = 0; i < 2; i++)
        if (g_udp[i].port && g_udp[i].port == dport) {
            g_udp[i].src = src;
            g_udp[i].sport = rd16(p);
            g_udp[i].len = (uint16_t)(ulen - 8);
            memcpy(g_udp[i].data, p + 8, ulen - 8u);
            g_udp[i].ready = 1;
        }
}

static int udp_send(uint32_t dst, uint16_t sport, uint16_t dport, const void *data, size_t n)
{
    uint8_t *u = g_tx + 34;
    if (n > 1472)
        return NET_ERR_PROTO;
    wr16(u, sport);
    wr16(u + 2, dport);
    wr16(u + 4, (uint16_t)(8 + n));
    wr16(u + 6, 0);
    memcpy(u + 8, data, n);
    uint16_t c = l4_csum(g_net.ip, dst, IP_UDP, u, 8 + n);
    wr16(u + 6, c ? c : 0xFFFF);
    return ip_send(dst, IP_UDP, 8 + n, 1000);
}

/* ---------------------------------------------------------------- TCP */
#define TCP_FIN 0x01
#define TCP_SYN 0x02
#define TCP_RST 0x04
#define TCP_PSH 0x08
#define TCP_ACK 0x10

enum { T_FREE, T_SYN_SENT, T_ESTAB, T_CLOSED };

#define TCP_RBUF (64 * 1024)
#define TCP_SBUF (16 * 1024)
#define TCP_NCONN 4
#define TCP_RTO_MIN 400
#define TCP_RTO_MAX 8000
#define TCP_MAX_RETRIES 10

struct net_conn {
    int state;
    uint32_t rip;
    uint16_t lport, rport;
    uint32_t iss, snd_una, snd_nxt, snd_wnd;
    uint32_t rcv_nxt;
    uint16_t mss;
    uint32_t slen;                  /* bytes in sbuf, sbuf[0] is seq snd_una */
    uint32_t rhead, rlen;           /* ring of received data */
    uint32_t last_adv;              /* window we last advertised */
    uint32_t ooo_s[16], ooo_e[16];  /* out-of-order ranges already in rbuf */
    int nooo;
    int have_fin;                   /* FIN seen (maybe ahead of a hole) */
    uint32_t fin_seq;
    int fin_rcvd, want_fin, fin_sent, fin_acked;
    int err;
    int user_closed;
    uint64_t rto_at;                /* 0 = timer off */
    uint32_t rto;
    int retries;
    uint64_t linger_until;
    uint8_t sbuf[TCP_SBUF];
    uint8_t rbuf[TCP_RBUF];
};
static struct net_conn g_tcp[TCP_NCONN];
static uint16_t g_next_port;

static uint32_t rwin(const struct net_conn *c)
{
    uint32_t f = TCP_RBUF - c->rlen;
    return f > 65535 ? 65535 : f;
}

static void tcp_emit(struct net_conn *c, uint32_t seq, uint8_t flags, const uint8_t *data, size_t n)
{
    uint8_t *t = g_tx + 34;
    size_t hl = 20;
    wr16(t, c->lport);
    wr16(t + 2, c->rport);
    wr32(t + 4, seq);
    wr32(t + 8, (flags & TCP_ACK) ? c->rcv_nxt : 0);
    if (flags & TCP_SYN) {
        t[20] = 2;          /* MSS option */
        t[21] = 4;
        wr16(t + 22, 1460);
        hl = 24;
    }
    t[12] = (uint8_t)((hl / 4) << 4);
    t[13] = flags;
    c->last_adv = rwin(c);
    wr16(t + 14, (uint16_t)c->last_adv);
    wr16(t + 16, 0);
    wr16(t + 18, 0);
    if (n)
        memcpy(t + hl, data, n);
    wr16(t + 16, l4_csum(g_net.ip, c->rip, IP_TCP, t, hl + n));
    ip_send(c->rip, IP_TCP, hl + n, 200);
}

static void tcp_rst_reply(uint32_t src, const uint8_t *t, size_t seglen, uint32_t dst)
{
    uint8_t flags = t[13];
    if (flags & TCP_RST)
        return;
    struct net_conn tmp;
    memset(&tmp, 0, offsetof(struct net_conn, sbuf));
    tmp.rip = src;
    tmp.lport = rd16(t + 2);
    tmp.rport = rd16(t);
    (void)dst;
    if (flags & TCP_ACK) {
        tcp_emit(&tmp, rd32(t + 8), TCP_RST, 0, 0);
    } else {
        tmp.rcv_nxt = rd32(t + 4) + (uint32_t)seglen + ((flags & TCP_SYN) ? 1 : 0) + ((flags & TCP_FIN) ? 1 : 0);
        tcp_emit(&tmp, 0, TCP_RST | TCP_ACK, 0, 0);
    }
}

static void timer_arm(struct net_conn *c) { c->rto_at = netp_ms() + c->rto; }

/* transmit whatever the peer's window allows */
static void tcp_output(struct net_conn *c)
{
    if (c->state != T_ESTAB)
        return;
    uint32_t inflight = c->snd_nxt - c->snd_una - (c->fin_sent ? 1u : 0u);
    uint32_t wnd = c->snd_wnd;
    while (inflight < c->slen && inflight < wnd) {
        uint32_t seg = c->slen - inflight;
        if (seg > c->mss)
            seg = c->mss;
        if (seg > wnd - inflight)
            seg = wnd - inflight;
        tcp_emit(c, c->snd_una + inflight, TCP_ACK | TCP_PSH, c->sbuf + inflight, seg);
        inflight += seg;
        c->snd_nxt = c->snd_una + inflight;
        if (!c->rto_at)
            timer_arm(c);
    }
    if (c->want_fin && !c->fin_sent && inflight == c->slen) {
        tcp_emit(c, c->snd_nxt, TCP_FIN | TCP_ACK, 0, 0);
        c->snd_nxt++;
        c->fin_sent = 1;
        if (!c->rto_at)
            timer_arm(c);
    }
}

static void tcp_free(struct net_conn *c) { c->state = T_FREE; }

static void tcp_fail(struct net_conn *c, int err)
{
    if (!c->err)
        c->err = err;
    c->state = T_CLOSED;
    c->rto_at = 0;
    if (c->user_closed)
        tcp_free(c);
}

static void tcp_timer(struct net_conn *c, uint64_t now)
{
    if (c->user_closed && now >= c->linger_until) {
        tcp_free(c);
        return;
    }
    if (!c->rto_at || now < c->rto_at)
        return;
    if (++c->retries > TCP_MAX_RETRIES) {
        tcp_fail(c, NET_ERR_TIMEOUT);
        return;
    }
    c->rto = c->rto * 2 > TCP_RTO_MAX ? TCP_RTO_MAX : c->rto * 2;
    if (c->state == T_SYN_SENT) {
        tcp_emit(c, c->iss, TCP_SYN, 0, 0);
        timer_arm(c);
        return;
    }
    /* go-back-N from snd_una (a zero window gets a 1-byte probe) */
    c->snd_nxt = c->snd_una;
    c->fin_sent = 0;
    c->rto_at = 0;
    if (!c->snd_wnd && c->slen)
        c->snd_wnd = 1;
    tcp_output(c);
    if (!c->rto_at && (c->slen || (c->want_fin && !c->fin_acked)))
        timer_arm(c);
}

/* place segment data into the receive ring at its sequence offset; data
 * beyond a hole is kept and remembered, so one lost frame costs a single
 * retransmission instead of the whole window */
static void rx_store(struct net_conn *c, uint32_t seq, const uint8_t *d, size_t n)
{
    int32_t off = seqdiff(seq, c->rcv_nxt);
    if (off < 0) {
        if ((size_t)-off >= n)
            return;                 /* entirely old (retransmission) */
        d += -off;
        n -= (size_t)-off;
        seq = c->rcv_nxt;
        off = 0;
    }
    uint32_t free = TCP_RBUF - c->rlen;
    if ((uint32_t)off >= free)
        return;
    if (n > free - (uint32_t)off)
        n = free - (uint32_t)off;
    if (!n)
        return;
    uint32_t base = c->rhead + c->rlen + (uint32_t)off;
    for (size_t i = 0; i < n; i++)
        c->rbuf[(base + i) % TCP_RBUF] = d[i];
    if (off == 0) {
        c->rcv_nxt += (uint32_t)n;
        c->rlen += (uint32_t)n;
    } else if (c->nooo < 16) {
        c->ooo_s[c->nooo] = seq;
        c->ooo_e[c->nooo] = seq + (uint32_t)n;
        c->nooo++;
    }
    /* absorb ranges the in-order edge has reached */
    for (int changed = 1; changed;) {
        changed = 0;
        for (int i = 0; i < c->nooo; i++) {
            if (seqdiff(c->ooo_s[i], c->rcv_nxt) > 0)
                continue;
            if (seqdiff(c->ooo_e[i], c->rcv_nxt) > 0) {
                uint32_t adv = c->ooo_e[i] - c->rcv_nxt;
                c->rcv_nxt += adv;
                c->rlen += adv;
                changed = 1;
            }
            c->ooo_s[i] = c->ooo_s[c->nooo - 1];
            c->ooo_e[i] = c->ooo_e[c->nooo - 1];
            c->nooo--;
            i--;
        }
    }
}

static void tcp_rx(uint32_t src, uint32_t dst, const uint8_t *t, size_t n)
{
    if (n < 20 || l4_csum(src, dst, IP_TCP, t, n) != 0)
        return;
    size_t hl = (size_t)(t[12] >> 4) * 4;
    if (hl < 20 || hl > n)
        return;
    uint16_t sport = rd16(t), dport = rd16(t + 2);
    uint32_t seq = rd32(t + 4), ack = rd32(t + 8);
    uint8_t fl = t[13];
    uint32_t win = rd16(t + 14);
    const uint8_t *data = t + hl;
    size_t dlen = n - hl;

    struct net_conn *c = 0;
    for (int i = 0; i < TCP_NCONN; i++)
        if (g_tcp[i].state != T_FREE && g_tcp[i].rip == src && g_tcp[i].rport == sport &&
            g_tcp[i].lport == dport)
            c = &g_tcp[i];
    if (!c || c->state == T_CLOSED) {
        if (!c)
            tcp_rst_reply(src, t, dlen, dst);
        return;
    }

    if (c->state == T_SYN_SENT) {
        if ((fl & TCP_ACK) && ack != c->iss + 1) {
            if (!(fl & TCP_RST))
                tcp_rst_reply(src, t, dlen, dst);
            return;
        }
        if (fl & TCP_RST) {
            if (fl & TCP_ACK)
                tcp_fail(c, NET_ERR_CONNECT);
            return;
        }
        if ((fl & TCP_SYN) && (fl & TCP_ACK)) {
            c->rcv_nxt = seq + 1;
            c->snd_una = c->snd_nxt = ack;
            c->snd_wnd = win;
            c->mss = 536;
            for (size_t o = 20; o + 1 < hl;) {      /* options: MSS */
                uint8_t k = t[o];
                if (k == 0)
                    break;
                if (k == 1) {
                    o++;
                    continue;
                }
                uint8_t l = t[o + 1];
                if (l < 2 || o + l > hl)
                    break;
                if (k == 2 && l == 4)
                    c->mss = rd16(t + o + 2);
                o += l;
            }
            if (c->mss > 1460)
                c->mss = 1460;
            if (c->mss < 64)
                c->mss = 64;
            c->state = T_ESTAB;
            c->rto_at = 0;
            c->retries = 0;
            c->rto = TCP_RTO_MIN * 2;
            tcp_emit(c, c->snd_nxt, TCP_ACK, 0, 0);
        }
        return;
    }

    /* ESTABLISHED (and the half-closed variants, tracked by flags) */
    if (fl & TCP_RST) {
        /* accept only an in-window RST (RFC 5961 lite) */
        if (seqdiff(seq, c->rcv_nxt) >= 0 && seqdiff(seq, c->rcv_nxt + rwin(c) + 1) <= 0)
            tcp_fail(c, NET_ERR_RESET);
        return;
    }
    if (fl & TCP_SYN) {          /* retransmitted SYN-ACK: our ACK was lost */
        tcp_emit(c, c->snd_nxt, TCP_ACK, 0, 0);
        return;
    }
    if (fl & TCP_ACK) {
        if (seqdiff(ack, c->snd_una) > 0 && seqdiff(ack, c->snd_nxt) <= 0) {
            uint32_t acked = ack - c->snd_una;
            if (c->fin_sent && ack == c->snd_nxt) {
                c->fin_acked = 1;
                acked--;
            }
            if (acked > c->slen)
                acked = c->slen;
            memmove(c->sbuf, c->sbuf + acked, c->slen - acked);
            c->slen -= acked;
            c->snd_una = ack;
            c->retries = 0;
            c->rto = TCP_RTO_MIN * 2;
            c->rto_at = (c->snd_nxt != c->snd_una) ? netp_ms() + c->rto : 0;
        }
        if (seqdiff(ack, c->snd_una) >= 0)
            c->snd_wnd = win;
    }

    int need_ack = 0;
    if (dlen) {
        need_ack = 1;           /* also a duplicate ACK for out-of-order data */
        if (!c->fin_rcvd)
            rx_store(c, seq, data, dlen);
    }
    if (fl & TCP_FIN) {
        need_ack = 1;
        if (!c->have_fin) {
            c->have_fin = 1;
            c->fin_seq = seq + (uint32_t)dlen;
        }
    }
    if (c->have_fin && !c->fin_rcvd && c->rcv_nxt == c->fin_seq) {
        c->rcv_nxt++;
        c->fin_rcvd = 1;
    }
    if (need_ack)
        tcp_emit(c, c->snd_nxt, TCP_ACK, 0, 0);
    if (c->fin_rcvd && c->fin_acked) {
        c->state = T_CLOSED;
        c->rto_at = 0;
        if (c->user_closed)
            tcp_free(c);
        return;
    }
    tcp_output(c);
}

/* -------------------------------------------------------------- poll */
static void ip_rx(const uint8_t *h, size_t n)
{
    if (n < 20 || (h[0] >> 4) != 4)
        return;
    size_t ihl = (size_t)(h[0] & 15) * 4, tot = rd16(h + 2);
    if (ihl < 20 || tot < ihl || tot > n || csum_fold(csum_add(0, h, ihl)) != 0)
        return;
    if (rd16(h + 6) & 0x3FFF)       /* fragments: not supported */
        return;
    uint32_t src = rd32(h + 12), dst = rd32(h + 16);
    int bcast = dst == 0xFFFFFFFF || (g_net.mask && (dst | g_net.mask) == 0xFFFFFFFF);
    if (g_net.ip && dst != g_net.ip && !bcast)
        return;
    const uint8_t *p = h + ihl;
    size_t pl = tot - ihl;
    switch (h[9]) {
    case IP_ICMP: if (!bcast) icmp_rx(src, p, pl); break;
    case IP_UDP: udp_rx(src, dst, p, pl); break;
    case IP_TCP: if (!bcast) tcp_rx(src, dst, p, pl); break;
    }
}

void net_poll(void)
{
    if (!g_net.nic)
        return;
    size_t n;
    int budget = 256;
    while (budget-- && (n = nic_recv(g_rxf, sizeof(g_rxf))) >= 14) {
        uint16_t type = rd16(g_rxf + 12);
        if (lose())
            continue;
        if (memcmp(g_rxf, g_net.mac, 6) && memcmp(g_rxf, BCAST, 6))
            continue;
        if (type == ETH_ARP)
            arp_rx(g_rxf + 14, n - 14);
        else if (type == ETH_IP)
            ip_rx(g_rxf + 14, n - 14);
    }
    uint64_t now = netp_ms();
    for (int i = 0; i < TCP_NCONN; i++)
        if (g_tcp[i].state != T_FREE)
            tcp_timer(&g_tcp[i], now);
}

/* ------------------------------------------------------------- DHCP */
static size_t dhcp_build(uint8_t *b, uint32_t xid, int type, uint32_t req_ip, uint32_t server)
{
    memset(b, 0, 240);
    b[0] = 1;
    b[1] = 1;
    b[2] = 6;
    wr32(b + 4, xid);
    wr16(b + 10, 0x8000);               /* broadcast reply */
    memcpy(b + 28, g_net.mac, 6);
    wr32(b + 236, 0x63825363);
    size_t n = 240;
    b[n++] = 53, b[n++] = 1, b[n++] = (uint8_t)type;
    b[n++] = 61, b[n++] = 7, b[n++] = 1;   /* client id */
    memcpy(b + n, g_net.mac, 6);
    n += 6;
    if (req_ip) {
        b[n++] = 50, b[n++] = 4;
        wr32(b + n, req_ip);
        n += 4;
    }
    if (server) {
        b[n++] = 54, b[n++] = 4;
        wr32(b + n, server);
        n += 4;
    }
    b[n++] = 55, b[n++] = 3, b[n++] = 1, b[n++] = 3, b[n++] = 6;
    b[n++] = 255;
    while (n < 300)
        b[n++] = 0;
    return n;
}

/* returns message type; fills offer fields */
static int dhcp_parse(const uint8_t *b, size_t n, uint32_t xid, uint32_t *yi, uint32_t *server,
                      uint32_t *mask, uint32_t *gw, uint32_t *dns)
{
    if (n < 240 || b[0] != 2 || rd32(b + 4) != xid || rd32(b + 236) != 0x63825363)
        return -1;
    *yi = rd32(b + 16);
    int type = -1;
    for (size_t o = 240; o < n;) {
        uint8_t k = b[o];
        if (k == 255)
            break;
        if (k == 0) {
            o++;
            continue;
        }
        if (o + 2 > n || o + 2 + b[o + 1] > n)
            break;
        uint8_t l = b[o + 1];
        const uint8_t *v = b + o + 2;
        if (k == 53 && l >= 1)
            type = v[0];
        else if (k == 54 && l >= 4)
            *server = rd32(v);
        else if (k == 1 && l >= 4)
            *mask = rd32(v);
        else if (k == 3 && l >= 4)
            *gw = rd32(v);
        else if (k == 6 && l >= 4)
            *dns = rd32(v);
        o += 2u + l;
    }
    return type;
}

static int dhcp_run(int timeout_ms)
{
    static uint8_t msg[320];
    uint32_t xid = rand32();
    uint32_t yi = 0, server = 0, mask = 0, gw = 0, dns = 0;
    uint64_t deadline = netp_ms() + (uint64_t)timeout_ms;
    g_udp[0].port = 68;
    int stage = 0;          /* 0: discover, 1: request */
    uint64_t resend = 0;
    while (netp_ms() < deadline) {
        if (netp_ms() >= resend) {
            size_t n = dhcp_build(msg, xid, stage ? 3 : 1, stage ? yi : 0, stage ? server : 0);
            g_udp[0].ready = 0;
            udp_send(0xFFFFFFFF, 68, 67, msg, n);
            resend = netp_ms() + 1000;
        }
        net_poll();
        if (!g_udp[0].ready)
            continue;
        g_udp[0].ready = 0;
        uint32_t y = 0, s = server, m = mask, g = gw, d = dns;
        int type = dhcp_parse(g_udp[0].data, g_udp[0].len, xid, &y, &s, &m, &g, &d);
        if (stage == 0 && type == 2) {          /* OFFER */
            yi = y, server = s, mask = m, gw = g, dns = d;
            stage = 1;
            resend = 0;
        } else if (stage == 1 && type == 5) {   /* ACK */
            g_net.ip = y ? y : yi;
            g_net.mask = m ? m : 0xFFFFFF00;
            g_net.gw = g;
            g_net.dns = d ? d : g;
            g_udp[0].port = 0;
            return 0;
        } else if (stage == 1 && type == 6) {   /* NAK: start over */
            stage = 0;
            resend = 0;
        }
    }
    g_udp[0].port = 0;
    return NET_ERR_TIMEOUT;
}

/* --------------------------------------------------------------- DNS */
typedef struct {
    char name[64];
    uint32_t ip;
    uint64_t expires;
} dns_cache_t;
static dns_cache_t g_dns_cache[8];
static int g_dns_next;

static size_t dns_skip_name(const uint8_t *m, size_t n, size_t o)
{
    while (o < n) {
        uint8_t l = m[o];
        if (l == 0)
            return o + 1;
        if ((l & 0xC0) == 0xC0)
            return o + 2;
        o += 1u + l;
    }
    return n + 1;
}

int dns_resolve(const char *name, uint32_t *ip, int timeout_ms)
{
    if (parse_ip(name, ip))
        return 0;
    if (!g_net.up)
        return NET_ERR_DOWN;
    size_t nl = strlen(name);
    if (!nl || nl > 253)
        return NET_ERR_DNS;
    uint64_t now = netp_ms();
    for (int i = 0; i < 8; i++)
        if (g_dns_cache[i].expires > now && !strcmp(g_dns_cache[i].name, name)) {
            *ip = g_dns_cache[i].ip;
            return 0;
        }
    uint8_t q[300];
    uint16_t id = (uint16_t)rand32();
    size_t n = 0;
    wr16(q, id);
    wr16(q + 2, 0x0100);        /* RD */
    wr16(q + 4, 1);
    wr16(q + 6, 0);
    wr16(q + 8, 0);
    wr16(q + 10, 0);
    n = 12;
    const char *s = name;
    while (*s) {
        const char *dot = s;
        while (*dot && *dot != '.')
            dot++;
        size_t l = (size_t)(dot - s);
        if (l == 0 || l > 63)
            return NET_ERR_DNS;
        q[n++] = (uint8_t)l;
        memcpy(q + n, s, l);
        n += l;
        s = *dot ? dot + 1 : dot;
    }
    q[n++] = 0;
    wr16(q + n, 1);             /* A */
    wr16(q + n + 2, 1);         /* IN */
    n += 4;

    uint16_t sport = (uint16_t)(20000 + (rand32() % 30000));
    g_udp[1].port = sport;
    uint64_t deadline = now + (uint64_t)timeout_ms, resend = 0;
    int tries = 0, rc = NET_ERR_TIMEOUT;
    while (netp_ms() < deadline) {
        if (netp_ms() >= resend) {
            if (tries++ >= 4)
                break;
            g_udp[1].ready = 0;
            udp_send(g_net.dns, sport, 53, q, n);
            resend = netp_ms() + 1500;
        }
        net_poll();
        if (netp_cancelled()) {
            rc = NET_ERR_CANCEL;
            break;
        }
        if (!g_udp[1].ready)
            continue;
        g_udp[1].ready = 0;
        const uint8_t *m = g_udp[1].data;
        size_t ml = g_udp[1].len;
        if (ml < 12 || rd16(m) != id || g_udp[1].src != g_net.dns || !(m[2] & 0x80))
            continue;
        if ((m[3] & 15) != 0) {
            rc = NET_ERR_DNS;   /* NXDOMAIN etc. */
            break;
        }
        size_t o = 12;
        for (int i = 0; i < rd16(m + 4) && o <= ml; i++)
            o = dns_skip_name(m, ml, o) + 4;
        int an = rd16(m + 6);
        rc = NET_ERR_DNS;
        for (int i = 0; i < an && o < ml; i++) {
            o = dns_skip_name(m, ml, o);
            if (o + 10 > ml)
                break;
            uint16_t type = rd16(m + o), cls = rd16(m + o + 2), rdl = rd16(m + o + 8);
            uint32_t ttl = rd32(m + o + 4);
            o += 10;
            if (o + rdl > ml)
                break;
            if (type == 1 && cls == 1 && rdl == 4) {
                *ip = rd32(m + o);
                dns_cache_t *e = &g_dns_cache[g_dns_next++ % 8];
                k_snprintf(e->name, sizeof(e->name), "%s", name);
                if (ttl < 30)
                    ttl = 30;
                if (ttl > 3600)
                    ttl = 3600;
                e->ip = *ip;
                e->expires = netp_ms() + (uint64_t)ttl * 1000;
                rc = 0;
                break;
            }
            o += rdl;
        }
        break;
    }
    g_udp[1].port = 0;
    return rc;
}

/* ------------------------------------------------------- netapi glue */
static int g_net_cancel;

int netp_cancelled(void)
{
    if (!g_net_cancel && con_interrupt_pending())
        g_net_cancel = 1;
    return g_net_cancel;
}

void netp_cancel_reset(void) { g_net_cancel = 0; }

static void log_putc(char ch, void *ctx)
{
    (void)ctx;
    con_putc(ch);
}

void netp_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    k_vformat(log_putc, 0, fmt, ap);
    va_end(ap);
}

int netp_connect(const char *host, uint16_t port, int timeout_ms, net_conn **out)
{
    if ((!g_net.up || !nic_link_up()) && net_retry(6000))
        return NET_ERR_DOWN;
    uint64_t deadline = netp_ms() + (uint64_t)timeout_ms;
    uint32_t ip;
    int rc = dns_resolve(host, &ip, timeout_ms < 6000 ? timeout_ms : 6000);
    if (rc)
        return rc;
    struct net_conn *c = 0;
    for (int i = 0; i < TCP_NCONN && !c; i++)
        if (g_tcp[i].state == T_FREE)
            c = &g_tcp[i];
    for (int i = 0; i < TCP_NCONN && !c; i++)     /* evict a lingering closed socket */
        if (g_tcp[i].user_closed) {
            c = &g_tcp[i];
        }
    if (!c)
        return NET_ERR_NOMEM;
    memset(c, 0, offsetof(struct net_conn, sbuf));
    if (!g_next_port)
        g_next_port = (uint16_t)(49152 + rand32() % 16000);
    c->lport = g_next_port++;
    if (g_next_port < 49152)
        g_next_port = 49152;
    c->rip = ip;
    c->rport = port;
    c->iss = rand32();
    c->snd_una = c->snd_nxt = c->iss;
    c->rto = 1000;
    c->state = T_SYN_SENT;
    tcp_emit(c, c->iss, TCP_SYN, 0, 0);
    c->snd_nxt = c->iss + 1;
    timer_arm(c);
    while (c->state == T_SYN_SENT) {
        net_poll();
        if (netp_ms() >= deadline || netp_cancelled()) {
            rc = netp_ms() >= deadline ? NET_ERR_TIMEOUT : NET_ERR_CANCEL;
            tcp_emit(c, c->snd_nxt, TCP_RST, 0, 0);
            tcp_free(c);
            return rc;
        }
    }
    if (c->state != T_ESTAB) {
        rc = c->err ? c->err : NET_ERR_CONNECT;
        tcp_free(c);
        return rc;
    }
    *out = c;
    return 0;
}

int netp_send(net_conn *c, const void *p, size_t n)
{
    const uint8_t *b = p;
    uint64_t deadline = netp_ms() + 30000;
    while (n) {
        if (c->state != T_ESTAB || c->want_fin)
            return c->err ? c->err : NET_ERR_RESET;
        uint32_t room = TCP_SBUF - c->slen;
        if (room) {
            uint32_t k = n < room ? (uint32_t)n : room;
            memcpy(c->sbuf + c->slen, b, k);
            c->slen += k;
            b += k;
            n -= k;
            tcp_output(c);
            continue;
        }
        net_poll();
        if (netp_ms() >= deadline)
            return NET_ERR_TIMEOUT;
        if (netp_cancelled())
            return NET_ERR_CANCEL;
    }
    return 0;
}

int netp_recv(net_conn *c, void *p, size_t n, int timeout_ms)
{
    uint64_t deadline = netp_ms() + (uint64_t)(timeout_ms > 0 ? timeout_ms : 0);
    for (;;) {
        if (c->rlen) {
            size_t k = n < c->rlen ? n : c->rlen;
            uint8_t *o = p;
            for (size_t i = 0; i < k; i++)
                o[i] = c->rbuf[(c->rhead + i) % TCP_RBUF];
            c->rhead = (c->rhead + (uint32_t)k) % TCP_RBUF;
            c->rlen -= (uint32_t)k;
            /* window update once a useful amount of space opened up */
            if (c->state == T_ESTAB && !c->fin_rcvd && rwin(c) >= c->last_adv + 2u * c->mss)
                tcp_emit(c, c->snd_nxt, TCP_ACK, 0, 0);
            return (int)k;
        }
        if (c->fin_rcvd)
            return 0;
        if (c->state != T_ESTAB)
            return c->err ? c->err : NET_ERR_RESET;
        net_poll();
        if (c->rlen)
            continue;
        if (netp_ms() >= deadline)
            return NET_ERR_TIMEOUT;
        if (netp_cancelled())
            return NET_ERR_CANCEL;
    }
}

void netp_close(net_conn *c)
{
    if (!c || c->state == T_FREE)
        return;
    c->user_closed = 1;
    c->linger_until = netp_ms() + 3000;
    if (c->state == T_ESTAB) {
        if (c->fin_rcvd || !c->rlen) {
            c->want_fin = 1;
            tcp_output(c);
        } else {
            /* unread data: abort rather than linger */
            tcp_emit(c, c->snd_nxt, TCP_RST | TCP_ACK, 0, 0);
            tcp_free(c);
        }
        return;
    }
    tcp_free(c);
}

/* ------------------------------------------------------------ public */
int net_ping(const char *host, int count)
{
    if (!g_net.up)
        net_retry(6000);
    uint32_t ip;
    int rc = dns_resolve(host, &ip, 5000);
    char ips[16];
    if (rc) {
        kprintf("  ping: cannot resolve %s (%s)\n", host, net_strerror(rc));
        return rc;
    }
    ip_to_str(ip, ips);
    int ok = 0;
    g_ping_id = (uint16_t)rand32();
    for (int seq = 1; seq <= count; seq++) {
        uint8_t *p = g_tx + 34;
        p[0] = 8;
        p[1] = 0;
        wr16(p + 2, 0);
        wr16(p + 4, g_ping_id);
        wr16(p + 6, (uint16_t)seq);
        for (int i = 0; i < 32; i++)
            p[8 + i] = (uint8_t)('a' + i % 26);
        wr16(p + 2, csum_fold(csum_add(0, p, 40)));
        uint64_t t0 = rdtsc();
        if (ip_send(ip, IP_ICMP, 40, 2000)) {
            kprintf("  ping %s: no route (ARP failed)\n", ips);
            return NET_ERR_CONNECT;
        }
        uint64_t deadline = netp_ms() + 2000;
        while (g_ping_seq_rx != seq && netp_ms() < deadline && !netp_cancelled())
            net_poll();
        if (g_ping_seq_rx == seq) {
            ok++;
            kprintf("  reply from %s: seq=%d time=%.2f ms\n", ips, seq, tsc_seconds(rdtsc() - t0) * 1000.0);
        } else {
            kprintf("  seq=%d: timeout\n", seq);
        }
    }
    return ok ? 0 : NET_ERR_TIMEOUT;
}

void net_info(void)
{
    char a[16], m[16], g[16], d[16];
    if (!g_net.nic) {
        kprintf("  network: no supported NIC. Supported: Intel e1000/e1000e (8254x, 8257x),\n"
                "  Atheros AR816x/AR817x, Realtek RTL8111/8168/8101. Found:\n");
        nic_list_pci();
        usb_info();
        return;
    }
    ip_to_str(g_net.ip, a);
    ip_to_str(g_net.mask, m);
    ip_to_str(g_net.gw, g);
    ip_to_str(g_net.dns, d);
    kprintf("  interfaces (* = in use):\n");
    nic_list();
    usb_info();
    kprintf("  mac      %02x:%02x:%02x:%02x:%02x:%02x\n", g_net.mac[0], g_net.mac[1], g_net.mac[2],
            g_net.mac[3], g_net.mac[4], g_net.mac[5]);
    kprintf("  ipv4     %s/%s  gw %s  dns %s  (%s)\n", a, m, g, d,
            !g_net.up ? "not configured" : g_net.dhcp ? "DHCP" : "static");
    kprintf("  frames   tx %lu (%lu KiB)  rx %lu (%lu KiB)  dropped %lu\n", g_nic_stats.tx_frames,
            g_nic_stats.tx_bytes >> 10, g_nic_stats.rx_frames, g_nic_stats.rx_bytes >> 10,
            g_nic_stats.rx_dropped);
}

int net_init(void)
{
    char opt[48];
    entropy_init();
    memset(&g_net, 0, sizeof(g_net));
    if (kcmdline_get("net", opt, sizeof(opt)) && !strcmp(opt, "0"))
        return NET_ERR_DOWN;
    if (kcmdline_get("netloss", opt, sizeof(opt)))
        g_loss = (uint32_t)k_atol(opt);
    if (nic_init(g_net.mac, g_net.nic_desc, sizeof(g_net.nic_desc)))
        return NET_ERR_DOWN;
    g_net.nic = 1;
    /* mix the MAC in so two VMs never share a key stream */
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, g_pool, 32);
    sha256_update(&c, g_net.mac, 6);
    sha256_final(&c, g_pool);

    /* a real PHY needs 2-4 s to autonegotiate; QEMU's is instant */
    uint64_t until = netp_ms() + 6000;
    while (!nic_link_up() && netp_ms() < until)
        net_poll();

    if (kcmdline_get("ip", opt, sizeof(opt)) && parse_ip(opt, &g_net.ip)) {
        const char *sl = opt;
        while (*sl && *sl != '/')
            sl++;
        int bits = *sl ? (int)k_atol(sl + 1) : 24;
        g_net.mask = bits <= 0 ? 0 : bits >= 32 ? 0xFFFFFFFF : ~((1u << (32 - bits)) - 1);
        if (!kcmdline_get("gw", opt, sizeof(opt)) || !parse_ip(opt, &g_net.gw))
            g_net.gw = (g_net.ip & g_net.mask) | 1;
        if (!kcmdline_get("dns", opt, sizeof(opt)) || !parse_ip(opt, &g_net.dns))
            g_net.dns = g_net.gw;
        g_net.up = 1;
        return 0;
    }
    if (!nic_link_up())
        return NET_ERR_DOWN;    /* no cable: net_retry() tries again on first use */
    return net_retry(8000);
}

int net_retry(int timeout_ms)
{
    if (!g_net.nic)
        return NET_ERR_DOWN;
    /* the interface we were using lost its link (cable pulled, phone
     * unplugged): start over on whichever interface has one */
    if (g_net.up && !nic_link_up())
        g_net.up = 0;
    if (g_net.up)
        return 0;
    if (nic_select(g_net.mac, g_net.nic_desc, sizeof(g_net.nic_desc)))
        memset(g_arp, 0, sizeof(g_arp));
    if (!nic_link_up()) {
        /* give a just-plugged cable a moment to negotiate */
        uint64_t until = netp_ms() + 3000;
        while (!nic_link_up() && netp_ms() < until)
            net_poll();
        if (!nic_link_up())
            return NET_ERR_DOWN;
    }
    if (dhcp_run(timeout_ms))
        return NET_ERR_TIMEOUT;
    g_net.dhcp = 1;
    g_net.up = 1;
    char opt[48];
    if (kcmdline_get("dns", opt, sizeof(opt)))
        parse_ip(opt, &g_net.dns);
    return 0;
}
