/* drivers/serial.c - 16550 UART on COM1 (0x3F8), 115200 8N1, polled */
#include "serial.h"
#include "../arch/x86_64/cpu.h"

#define COM1 0x3F8

static int g_serial_ok;
static int g_tx_room;   /* bytes we may write before polling LSR again */

int serial_init(void)
{
    outb(COM1 + 1, 0x00);   /* no interrupts */
    outb(COM1 + 3, 0x80);   /* DLAB */
    outb(COM1 + 0, 0x01);   /* divisor 1 = 115200 */
    outb(COM1 + 1, 0x00);
    outb(COM1 + 3, 0x03);   /* 8N1 */
    outb(COM1 + 2, 0xC7);   /* FIFO enable/clear, 14-byte threshold */
    outb(COM1 + 4, 0x1E);   /* loopback test mode */
    outb(COM1 + 0, 0xAE);
    if (inb(COM1 + 0) != 0xAE) {
        g_serial_ok = 0;
        return 0;
    }
    outb(COM1 + 4, 0x0F);   /* normal: DTR | RTS | OUT1 | OUT2 */
    g_serial_ok = 1;
    return 1;
}

int serial_present(void) { return g_serial_ok; }

void serial_putc(char c)
{
    if (!g_serial_ok)
        return;
    /* THRE set => the 16-byte TX FIFO is empty, so fill it without re-polling.
     * Saves one port read (a VM exit under KVM) per byte. */
    if (g_tx_room == 0) {
        for (uint32_t spin = 0; !(inb(COM1 + 5) & 0x20); spin++) {
            if (spin > 1000000)
                return;     /* line stuck; drop byte rather than hang */
            cpu_relax();
        }
        g_tx_room = 16;
    }
    g_tx_room--;
    outb(COM1, (uint8_t)c);
}

void serial_write(const char *s)
{
    while (*s) {
        if (*s == '\n')
            serial_putc('\r');
        serial_putc(*s++);
    }
}

int serial_getc(void)
{
    if (!g_serial_ok)
        return -1;
    if (inb(COM1 + 5) & 0x01)
        return inb(COM1);
    return -1;
}
