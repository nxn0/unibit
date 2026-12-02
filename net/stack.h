/* net/stack.h - bare-metal IPv4 stack: Ethernet, ARP, IPv4, ICMP echo, UDP,
 * DHCP client, DNS resolver, TCP client.  Polled, single-threaded (BSP). */
#ifndef UNIBIT_STACK_H
#define UNIBIT_STACK_H

#include <stdint.h>

typedef struct {
    int nic;                /* a NIC was found and initialised */
    int up;                 /* we have an address */
    int dhcp;               /* address came from DHCP */
    uint8_t mac[6];
    uint32_t ip, mask, gw, dns;     /* host byte order */
    char nic_desc[96];
} netcfg_t;

extern netcfg_t g_net;

int  net_init(void);        /* probe NIC, DHCP (or ip=/gw=/dns= from the cmdline) */
/* not up yet (cable plugged in late, DHCP lost): try link + DHCP again */
int  net_retry(int timeout_ms);
void net_poll(void);        /* drain the NIC and run TCP timers */
void net_info(void);        /* print configuration and counters */
int  net_ping(const char *host, int count);
int  dns_resolve(const char *name, uint32_t *ip, int timeout_ms);
void ip_to_str(uint32_t ip, char out[16]);

#endif
