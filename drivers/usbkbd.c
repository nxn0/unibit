/* drivers/usbkbd.c - USB HID keyboard (boot protocol). Once the kernel takes
 * the xHCI controller away from the firmware, the BIOS's emulation of a USB
 * keyboard as PS/2 stops, so on a desktop this is the keyboard. */
#include "usb.h"
#include "keyboard.h"
#include "../kernel/lib.h"
#include "../arch/x86_64/cpu.h"

static uint8_t g_rep[2][64] __attribute__((aligned(64)));
static uint8_t g_prev[8];
static usb_dev_t *g_dev;
static uint8_t g_ep;
static char g_q[64];
static unsigned g_qh, g_qt;
static int g_rep_key;           /* usage held down, for typematic repeat */
static uint8_t g_rep_mod;
static uint64_t g_rep_next;

static const char g_lo[0x39] = {
    [0x04] = 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q',
    'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '1', '2', '3', '4', '5', '6', '7', '8', '9', '0',
    '\n', 0x1B, '\b', '\t', ' ', '-', '=', '[', ']', '\\', 0, ';', '\'', '`', ',', '.', '/',
};
static const char g_hi[0x39] = {
    [0x04] = 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q',
    'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '!', '@', '#', '$', '%', '^', '&', '*', '(', ')',
    '\n', 0x1B, '\b', '\t', ' ', '_', '+', '{', '}', '|', 0, ':', '"', '~', '<', '>', '?',
};
static int g_caps;

static int to_ascii(uint8_t mod, uint8_t u)
{
    int shift = (mod & 0x22) != 0, ctrl = (mod & 0x11) != 0;
    char c = 0;
    if (u < 0x39)
        c = shift ? g_hi[u] : g_lo[u];
    else if (u >= 0x59 && u <= 0x61)
        c = (char)('1' + (u - 0x59));       /* keypad digits */
    else if (u == 0x62)
        c = '0';
    else if (u == 0x58)
        c = '\n';
    else if (u == 0x54)
        c = '/';
    else if (u == 0x55)
        c = '*';
    else if (u == 0x56)
        c = '-';
    else if (u == 0x57)
        c = '+';
    else if (u == 0x63)
        c = '.';
    if (!c)
        return -1;
    if (g_caps && u >= 0x04 && u <= 0x1D)
        c = shift ? (char)(c + 32) : (char)(c - 32);
    if (ctrl) {
        if (c == 'c' || c == 'C')
            return 0x03;
        if (c == 'u' || c == 'U')
            return 0x15;
        if (c == 'l' || c == 'L')
            return 0x0C;
        return -1;
    }
    return c;
}

static void push(int c)
{
    if (c < 0 || g_qh - g_qt >= sizeof(g_q))
        return;
    g_q[g_qh++ % sizeof(g_q)] = (char)c;
}

static void report(const uint8_t *r)
{
    for (int i = 2; i < 8; i++) {
        uint8_t u = r[i];
        if (u < 4)
            continue;           /* none / rollover error */
        int was = 0;
        for (int j = 2; j < 8; j++)
            if (g_prev[j] == u)
                was = 1;
        if (was)
            continue;
        if (u == 0x39) {
            g_caps ^= 1;
            continue;
        }
        push(to_ascii(r[0], u));
        g_rep_key = u;
        g_rep_mod = r[0];
        g_rep_next = rdtsc() + g_tsc_hz / 2;    /* 500 ms delay */
    }
    int held = 0;
    for (int i = 2; i < 8; i++)
        if (r[i] == g_rep_key)
            held = 1;
    if (!held)
        g_rep_key = 0;
    memcpy(g_prev, r, 8);
}

static int kb_probe(usb_dev_t *d)
{
    static uint8_t cfg[1024];
    int n = usb_get_config(d, 0, cfg, sizeof(cfg));
    if (n < 9)
        return -1;
    int iface = -1, cur = -1, is_kbd = 0;
    usb_ep_t ep = { 0 };
    for (int o = 0; o + 2 <= n && cfg[o] >= 2 && o + cfg[o] <= n; o += cfg[o]) {
        const uint8_t *x = cfg + o;
        if (x[1] == USB_DT_INTERFACE && x[0] >= 9) {
            if (is_kbd && ep.addr)
                break;
            cur = x[2];
            is_kbd = x[5] == 3 && x[6] == 1 && x[7] == 1;      /* HID, boot, keyboard */
            if (is_kbd)
                iface = cur;
        } else if (x[1] == USB_DT_ENDPOINT && x[0] >= 7 && is_kbd && (x[2] & 0x80) &&
                   (x[3] & 3) == 3 && !ep.addr) {
            ep.addr = x[2];
            ep.type = 3;
            ep.mps = (uint16_t)((x[4] | x[5] << 8) & 0x7FF);
            ep.interval = x[6];
        }
    }
    if (iface < 0 || !ep.addr || g_dev)
        return -1;
    if (usb_configure(d, cfg[5], &ep, 1))
        return -1;
    usb_control(d, 0x21, 0x0B, 0, (uint16_t)iface, 0, 0, 500);   /* SET_PROTOCOL boot */
    usb_control(d, 0x21, 0x0A, 0, (uint16_t)iface, 0, 0, 500);   /* SET_IDLE: report on change */
    g_dev = d;
    g_ep = ep.addr;
    memset(g_prev, 0, sizeof(g_prev));
    uint32_t len = ep.mps < 8 ? ep.mps : 8;
    usb_submit(d, g_ep, g_rep[0], len, 0);
    usb_submit(d, g_ep, g_rep[1], len, 1);
    return 0;
}

static void kb_disconnect(usb_dev_t *d)
{
    if (d == g_dev) {
        g_dev = 0;
        g_rep_key = 0;
    }
}

static void kb_complete(usb_dev_t *d, uint8_t ep, int tag, int code, uint32_t len)
{
    if (d != g_dev || ep != g_ep || tag < 0 || tag > 1)
        return;
    if ((code == 1 || code == 13) && len >= 8)
        report(g_rep[tag]);
    usb_submit(d, g_ep, g_rep[tag], 8, tag);
}

static const usb_driver_t g_kbd_drv = { "usb-keyboard", kb_probe, kb_disconnect, kb_complete };

void usbkbd_register(void) { usb_register(&g_kbd_drv); }

int usbkbd_getc(void)
{
    static uint64_t next_poll;
    if (!usb_active())
        return -1;
    uint64_t now = rdtsc();
    if (now >= next_poll) {
        next_poll = now + g_tsc_hz / 500;       /* 2 ms */
        usb_poll();
    }
    if (g_rep_key && now >= g_rep_next) {
        push(to_ascii(g_rep_mod, (uint8_t)g_rep_key));
        g_rep_next = now + g_tsc_hz / 30;
    }
    if (g_qt == g_qh)
        return -1;
    return (unsigned char)g_q[g_qt++ % sizeof(g_q)];
}
