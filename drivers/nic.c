/* drivers/nic.c - the network interfaces found at boot, and which one the
 * stack uses. Every driver that finds hardware stays initialised, so a cable
 * plugged in later, or a phone that starts USB tethering, can take over. */
#include "nic.h"
#include "pci.h"
#include "usb.h"
#include "../kernel/lib.h"

extern const char *kcmdline_get(const char *key, char *out, int max);

nic_stats_t g_nic_stats;

static const nic_driver_t *const g_drivers[] = { &nic_e1000, &nic_alx, &nic_rtl8169, &nic_usbnet };
#define NDRV (sizeof(g_drivers) / sizeof(g_drivers[0]))
static const nic_driver_t *g_found[NDRV];
static uint8_t g_mac[NDRV][6];
static char g_desc[NDRV][96];
static int g_nfound, g_active = -1;

static void refresh(int i)
{
    if (g_found[i]->info)
        g_found[i]->info(g_mac[i], g_desc[i], sizeof(g_desc[i]));
}

static void report(int i, uint8_t mac[6], char *desc, size_t cap)
{
    refresh(i);
    memcpy(mac, g_mac[i], 6);
    k_snprintf(desc, cap, "%s", g_desc[i]);
}

int nic_init(uint8_t mac[6], char *desc, size_t cap)
{
    char opt[8];
    int want_usb = !(kcmdline_get("usb", opt, sizeof(opt)) && !strcmp(opt, "0"));
    if (want_usb)
        usb_init();
    for (size_t i = 0; i < NDRV; i++) {
        if (g_drivers[i] == &nic_usbnet && !want_usb)
            continue;
        if (!g_drivers[i]->init(g_mac[g_nfound], g_desc[g_nfound], sizeof(g_desc[0])))
            g_found[g_nfound++] = g_drivers[i];
    }
    if (!g_nfound)
        return -1;
    g_active = 0;
    for (int i = 0; i < g_nfound; i++)
        if (g_found[i]->link_up()) {
            g_active = i;
            break;
        }
    report(g_active, mac, desc, cap);
    return 0;
}

int nic_select(uint8_t mac[6], char *desc, size_t cap)
{
    if (g_active < 0)
        return 0;
    if (g_found[g_active]->link_up()) {
        report(g_active, mac, desc, cap);   /* e.g. the phone's MAC arrived */
        return 0;
    }
    for (int i = 0; i < g_nfound; i++)
        if (i != g_active && g_found[i]->link_up()) {
            g_active = i;
            report(i, mac, desc, cap);
            return 1;
        }
    return 0;
}

int nic_link_up(void) { return g_active >= 0 ? g_found[g_active]->link_up() : 0; }

int nic_send(const void *frame, size_t len)
{
    if (g_active < 0)
        return -1;
    int rc = g_found[g_active]->send(frame, len);
    if (!rc) {
        g_nic_stats.tx_frames++;
        g_nic_stats.tx_bytes += len;
    }
    return rc;
}

size_t nic_recv(void *buf, size_t cap)
{
    if (g_active < 0)
        return 0;
    size_t n = g_found[g_active]->recv(buf, cap);
    if (n) {
        g_nic_stats.rx_frames++;
        g_nic_stats.rx_bytes += n;
    }
    return n;
}

const char *nic_driver_name(void) { return g_active >= 0 ? g_found[g_active]->name : "none"; }

void nic_list(void)
{
    for (int i = 0; i < g_nfound; i++) {
        refresh(i);
        kprintf("  %c %s: %s, link %s\n", i == g_active ? '*' : ' ', g_found[i]->name, g_desc[i],
                g_found[i]->link_up() ? "up" : "down");
    }
}

static void list_one(const pci_dev_t *d, uint32_t class_rev, void *ctx)
{
    int *n = ctx;
    uint8_t cls = (uint8_t)(class_rev >> 24), sub = (uint8_t)(class_rev >> 16);
    if (cls != 0x02)
        return;
    kprintf("  pci %02x:%02x.%x  %04x:%04x  %s\n", d->bus, d->dev, d->fn, d->vendor, d->device,
            sub == 0x00 ? "Ethernet controller" : sub == 0x80 ? "network controller (Wi-Fi?)"
                                                           : "network controller");
    (*n)++;
}

void nic_list_pci(void)
{
    int n = 0;
    pci_scan(list_one, &n);
    if (!n)
        kprintf("  no PCI network controllers\n");
}
