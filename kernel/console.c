/* kernel/console.c - every byte goes to both VGA (0xB8000) and COM1; input is
 * merged from COM1 and the PS/2 keyboard so the same session works in a QEMU
 * window, in -nographic mode, or on real hardware. */
#include "console.h"
#include "lib.h"
#include "../drivers/serial.h"
#include "../drivers/vga.h"
#include "../drivers/keyboard.h"
#include "../arch/x86_64/cpu.h"

static const uint8_t g_vga_attr[] = {
    [COL_TEXT] = 0x07, [COL_DIM] = 0x08, [COL_ACCENT] = 0x0D, [COL_USER] = 0x0F,
    [COL_AGENT] = 0x0B, [COL_OK] = 0x0A, [COL_WARN] = 0x0E, [COL_ERR] = 0x0C,
    [COL_BANNER] = 0x0E,
};
static const char *const g_ansi[] = {
    [COL_TEXT] = "\x1b[0m", [COL_DIM] = "\x1b[0;90m", [COL_ACCENT] = "\x1b[0;95m",
    [COL_USER] = "\x1b[0;1;97m", [COL_AGENT] = "\x1b[0;96m", [COL_OK] = "\x1b[0;92m",
    [COL_WARN] = "\x1b[0;93m", [COL_ERR] = "\x1b[0;1;91m", [COL_BANNER] = "\x1b[0;1;93m",
};

static int g_esc_state;     /* swallow ANSI escape sequences from serial input */
static int g_pending_irq;   /* Ctrl-C seen while polling */
static int g_last_cr;

/* type-ahead: keys typed while the model is generating are drained by the
 * Ctrl-C poll; keep them here so the next con_readline() sees them */
#define TYPEAHEAD 256
static uint8_t g_ta[TYPEAHEAD];
static unsigned g_ta_head, g_ta_tail;   /* free-running; head - tail = count */

void con_init(void)
{
    serial_init();
    vga_init();
    kbd_init();
}

void con_putc(char c)
{
    if (c == '\n')
        serial_putc('\r');
    serial_putc(c);
    vga_putc(c);
}

void con_write(const char *s)
{
    while (*s)
        con_putc(*s++);
    vga_sync_cursor();
}

void con_write_n(const char *s, size_t n)
{
    for (size_t i = 0; i < n; i++)
        con_putc(s[i]);
    vga_sync_cursor();
}

void con_set_color(con_color_t c)
{
    const char *a = g_ansi[c];
    while (*a)
        serial_putc(*a++);
    vga_set_attr(g_vga_attr[c]);
}

void con_status(const char *left, const char *right) { vga_status(left, right); }

void con_clear(void)
{
    serial_write("\x1b[2J\x1b[H");
    vga_clear();
}

static void kp_putc(char c, void *ctx)
{
    (void)ctx;
    con_putc(c);
}

int kprintf(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int r = k_vformat(kp_putc, 0, fmt, ap);
    va_end(ap);
    vga_sync_cursor();
    return r;
}

static int getc_raw(void)
{
    int c = serial_getc();
    if (c >= 0) {
        /* drop VT100 escape sequences (arrow keys etc.) */
        if (g_esc_state == 1) {
            g_esc_state = (c == '[' || c == 'O') ? 2 : 0;
            return -1;
        }
        if (g_esc_state == 2) {
            if (c >= 0x40 && c <= 0x7E)
                g_esc_state = 0;
            return -1;
        }
        if (c == 0x1B) {
            g_esc_state = 1;
            return -1;
        }
        if (c == '\r') {
            g_last_cr = 1;
            return '\n';
        }
        if (c == '\n' && g_last_cr) {   /* CR LF -> one newline */
            g_last_cr = 0;
            return -1;
        }
        g_last_cr = 0;
        if (c == 0x7F)
            return '\b';
        return c;
    }
    return kbd_getc();
}

int con_getc_nonblock(void)
{
    if (g_ta_head != g_ta_tail)
        return g_ta[g_ta_tail++ % TYPEAHEAD];
    return getc_raw();
}

int con_interrupt_pending(void)
{
    int c;
    while ((c = getc_raw()) >= 0) {
        if (c == 0x03) {
            g_pending_irq = 1;
            g_ta_head = g_ta_tail = 0;  /* Ctrl-C discards what was typed ahead */
        } else if (g_ta_head - g_ta_tail < TYPEAHEAD) {
            g_ta[g_ta_head++ % TYPEAHEAD] = (uint8_t)c;
        }
    }
    /* a lone ESC from the serial side is swallowed by the parser above */
    int r = g_pending_irq;
    g_pending_irq = 0;
    return r;
}

int con_readline(char *buf, int max)
{
    int n = 0;
    for (;;) {
        int c = con_getc_nonblock();
        if (c < 0) {
            vga_flush(1);           /* waiting for input: screen must be current */
            cpu_relax();
            continue;
        }
        if (c == '\n') {
            con_putc('\n');
            buf[n] = 0;
            return n;
        }
        if (c == 0x03) {
            con_write("^C\n");
            buf[0] = 0;
            return -1;
        }
        if (c == '\b') {
            if (n > 0) {
                /* erase a whole UTF-8 sequence */
                do {
                    n--;
                } while (n > 0 && ((uint8_t)buf[n] & 0xC0) == 0x80);
                con_write("\b \b");
            }
            continue;
        }
        if (c == 0x15) {        /* Ctrl-U: kill line */
            while (n > 0) {
                n--;
                if (((uint8_t)buf[n] & 0xC0) != 0x80)
                    con_write("\b \b");
            }
            continue;
        }
        if (c == '\t')
            c = ' ';
        if ((c < 0x20 && c != '\t') || n >= max - 1)
            continue;
        buf[n++] = (char)c;
        con_putc((char)c);
    }
}
