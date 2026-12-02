/* drivers/pci.h - legacy PCI configuration space (ports 0xCF8/0xCFC) */
#ifndef UNIBIT_PCI_H
#define UNIBIT_PCI_H

#include <stdint.h>

typedef struct {
    uint8_t bus, dev, fn;
    uint16_t vendor, device;
    uint32_t bar[6];
} pci_dev_t;

uint32_t pci_read32(const pci_dev_t *d, uint8_t off);
void     pci_write32(const pci_dev_t *d, uint8_t off, uint32_t v);
/* find the first function matching vendor and any of devs[] (0-terminated) */
int      pci_find(uint16_t vendor, const uint16_t *devs, pci_dev_t *out);
/* 64-bit aware memory BAR base address */
uint64_t pci_bar_mem(const pci_dev_t *d, int i);

uint16_t pci_read16(const pci_dev_t *d, uint8_t off);
void     pci_write16(const pci_dev_t *d, uint8_t off, uint16_t v);
/* config-space offset of capability `id`, or 0 */
int      pci_find_cap(const pci_dev_t *d, uint8_t id);
/* power to D0, enable memory/IO decode and bus mastering */
void     pci_enable(const pci_dev_t *d);
/* call fn for every function present (class_rev = config dword 0x08) */
void     pci_scan(void (*fn)(const pci_dev_t *d, uint32_t class_rev, void *ctx), void *ctx);

#endif
