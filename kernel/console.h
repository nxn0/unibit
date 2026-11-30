/* kernel/console.h - mirrored VGA + serial console with colors and line input */
#ifndef UNIBIT_CONSOLE_H
#define UNIBIT_CONSOLE_H

#include <stddef.h>

typedef enum {
    COL_TEXT = 0,
    COL_DIM,
    COL_ACCENT,
    COL_USER,
    COL_AGENT,
    COL_OK,
    COL_WARN,
    COL_ERR,
    COL_BANNER,
} con_color_t;

void con_init(void);
void con_putc(char c);
void con_write(const char *s);
void con_write_n(const char *s, size_t n);
void con_set_color(con_color_t c);
void con_status(const char *left, const char *right);
void con_clear(void);

int  con_getc_nonblock(void);     /* merged serial + keyboard input, -1 if none */
int  con_readline(char *buf, int max);   /* returns length, -1 on Ctrl-C */
int  con_interrupt_pending(void); /* Ctrl-C / Esc pressed during generation */

#endif
