/* drivers/pci.c - legacy PCI configuration mechanism #1 */
#include "pci.h"
#include "../arch/x86_64/cpu.h"

static inline uint32_t inl(uint16_t p)
{
    uint32_t v;
    __asm__ volatile("inl %1, %0" : "=a"(v) : "Nd"(p));
    return v;
}

static uint32_t cfg_addr(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off)
{
    return 0x80000000u | ((uint32_t)bus << 16) | ((uint32_t)dev << 11) | ((uint32_t)fn << 8) | (off & 0xFC);
}

static uint32_t cfg_read(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off)
{
    outl(0xCF8, cfg_addr(bus, dev, fn, off));
    return inl(0xCFC);
}

uint32_t pci_read32(const pci_dev_t *d, uint8_t off) { return cfg_read(d->bus, d->dev, d->fn, off); }

void pci_write32(const pci_dev_t *d, uint8_t off, uint32_t v)
{
    outl(0xCF8, cfg_addr(d->bus, d->dev, d->fn, off));
    outl(0xCFC, v);
}

int pci_find(uint16_t vendor, const uint16_t *devs, pci_dev_t *out)
{
    for (int bus = 0; bus < 256; bus++)
        for (int dev = 0; dev < 32; dev++) {
            uint32_t id0 = cfg_read((uint8_t)bus, (uint8_t)dev, 0, 0);
            if ((id0 & 0xFFFF) == 0xFFFF)
                continue;
            int nfn = (cfg_read((uint8_t)bus, (uint8_t)dev, 0, 0x0C) >> 16) & 0x80 ? 8 : 1;
            for (int fn = 0; fn < nfn; fn++) {
                uint32_t id = cfg_read((uint8_t)bus, (uint8_t)dev, (uint8_t)fn, 0);
                if ((id & 0xFFFF) != vendor)
                    continue;
                for (const uint16_t *p = devs; *p; p++) {
                    if ((id >> 16) != *p)
                        continue;
                    out->bus = (uint8_t)bus;
                    out->dev = (uint8_t)dev;
                    out->fn = (uint8_t)fn;
                    out->vendor = vendor;
                    out->device = *p;
                    for (int i = 0; i < 6; i++)
                        out->bar[i] = pci_read32(out, (uint8_t)(0x10 + 4 * i));
                    return 1;
                }
            }
        }
    return 0;
}

uint64_t pci_bar_mem(const pci_dev_t *d, int i)
{
    uint32_t b = d->bar[i];
    if (b & 1)
        return 0;   /* I/O BAR */
    uint64_t base = b & ~0xFull;
    if (((b >> 1) & 3) == 2 && i < 5)
        base |= (uint64_t)d->bar[i + 1] << 32;
    return base;
}

uint16_t pci_read16(const pci_dev_t *d, uint8_t off)
{
    return (uint16_t)(pci_read32(d, off & 0xFC) >> ((off & 2) * 8));
}

void pci_write16(const pci_dev_t *d, uint8_t off, uint16_t v)
{
    uint32_t w = pci_read32(d, off & 0xFC);
    int sh = (off & 2) * 8;
    w = (w & ~(0xFFFFu << sh)) | ((uint32_t)v << sh);
    pci_write32(d, off & 0xFC, w);
}

int pci_find_cap(const pci_dev_t *d, uint8_t id)
{
    if (!(pci_read16(d, 0x06) & 0x10))     /* status: capability list */
        return 0;
    uint8_t p = (uint8_t)(pci_read32(d, 0x34) & 0xFC);
    for (int guard = 0; p && guard < 48; guard++) {
        uint32_t h = pci_read32(d, p);
        if ((h & 0xFF) == id)
            return p;
        p = (uint8_t)((h >> 8) & 0xFC);
    }
    return 0;
}

static void spin_ms(int ms)
{
    uint64_t end = rdtsc() + g_tsc_hz / 1000 * (uint64_t)ms;
    while (rdtsc() < end)
        cpu_relax();
}

void pci_enable(const pci_dev_t *d)
{
    /* firmware may have left the function in D3hot */
    int pm = pci_find_cap(d, 0x01);
    if (pm) {
        uint16_t csr = pci_read16(d, (uint8_t)(pm + 4));
        if (csr & 3) {
            pci_write16(d, (uint8_t)(pm + 4), (uint16_t)(csr & ~3));
            spin_ms(10);        /* D3hot -> D0 recovery time */
        }
    }
    /* memory + I/O decode, bus mastering */
    uint16_t cmd = pci_read16(d, 0x04);
    pci_write16(d, 0x04, (uint16_t)(cmd | 0x0007));
}

void pci_scan(void (*cb)(const pci_dev_t *d, uint32_t class_rev, void *ctx), void *ctx)
{
    for (int bus = 0; bus < 256; bus++)
        for (int dev = 0; dev < 32; dev++) {
            if ((cfg_read((uint8_t)bus, (uint8_t)dev, 0, 0) & 0xFFFF) == 0xFFFF)
                continue;
            int nfn = (cfg_read((uint8_t)bus, (uint8_t)dev, 0, 0x0C) >> 16) & 0x80 ? 8 : 1;
            for (int fn = 0; fn < nfn; fn++) {
                uint32_t id = cfg_read((uint8_t)bus, (uint8_t)dev, (uint8_t)fn, 0);
                if ((id & 0xFFFF) == 0xFFFF)
                    continue;
                pci_dev_t d = { (uint8_t)bus, (uint8_t)dev, (uint8_t)fn, (uint16_t)id,
                                (uint16_t)(id >> 16), { 0 } };
                for (int i = 0; i < 6; i++)
                    d.bar[i] = pci_read32(&d, (uint8_t)(0x10 + 4 * i));
                cb(&d, pci_read32(&d, 0x08), ctx);
            }
        }
}
