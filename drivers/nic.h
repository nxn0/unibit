/* drivers/nic.h - one Ethernet interface for the network stack, whichever
 * driver found hardware: Intel e1000/e1000e, Qualcomm Atheros AR816x/AR817x
 * (alx), Realtek RTL8111/8168/8101 (r8169), or a USB tethered phone. All
 * drivers are polled: the stack calls nic_recv() from its poll loop. */
#ifndef UNIBIT_NIC_H
#define UNIBIT_NIC_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *name;
    /* find + bring up the device; fill mac and a one-line description; 0 = ok */
    int    (*init)(uint8_t mac[6], char *desc, size_t cap);
    int    (*link_up)(void);
    int    (*send)(const void *frame, size_t len);     /* 0 ok */
    size_t (*recv)(void *buf, size_t cap);             /* frame length or 0 */
    /* optional: current MAC + description (USB: the phone may come later) */
    void   (*info)(uint8_t mac[6], char *desc, size_t cap);
} nic_driver_t;

typedef struct {
    uint64_t tx_frames, rx_frames, tx_bytes, rx_bytes, rx_dropped, tx_busy;
} nic_stats_t;
extern nic_stats_t g_nic_stats;

/* probe every driver (PCI NICs, then USB tethering); the active interface is
 * the first one with a link, else the first found. 0 when any was found */
int    nic_init(uint8_t mac[6], char *desc, size_t cap);
/* switch to another interface if the active one has no link and another has
 * (cable pulled, phone plugged in). Returns 1 when it switched */
int    nic_select(uint8_t mac[6], char *desc, size_t cap);
void   nic_list(void);             /* every interface found, with link state */
int    nic_link_up(void);
int    nic_send(const void *frame, size_t len);
size_t nic_recv(void *buf, size_t cap);
const char *nic_driver_name(void);
/* list PCI network controllers (for "no supported NIC" diagnostics) */
void   nic_list_pci(void);

extern const nic_driver_t nic_e1000, nic_alx, nic_rtl8169, nic_usbnet;

#endif
