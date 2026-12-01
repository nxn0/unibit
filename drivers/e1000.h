/* drivers/e1000.h - Intel 8254x / 82574 ("e1000", "e1000e") NIC, polled */
#ifndef UNIBIT_E1000_H
#define UNIBIT_E1000_H

#include <stddef.h>
#include <stdint.h>

int  e1000_init(uint8_t mac[6], char *desc, size_t desc_cap);   /* 0 if a NIC was found */
int  e1000_link_up(void);
int  e1000_send(const void *frame, size_t len);                   /* 0 ok */
/* next received frame (copied); returns its length or 0 if none */
size_t e1000_recv(void *buf, size_t cap);

typedef struct {
    uint64_t tx_frames, rx_frames, tx_bytes, rx_bytes, rx_dropped, tx_busy;
} nic_stats_t;
extern nic_stats_t g_nic_stats;

#endif
