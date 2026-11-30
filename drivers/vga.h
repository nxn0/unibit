/* drivers/vga.h - 80x25 VGA text mode with status bar + scroll region */
#ifndef UNIBIT_VGA_H
#define UNIBIT_VGA_H

#include <stdint.h>

#define VGA_COLS 80
#define VGA_ROWS 25

void vga_init(void);
void vga_set_attr(uint8_t attr);
void vga_putc(char c);          /* UTF-8 aware; maps common glyphs to CP437 */
void vga_clear(void);
void vga_sync_cursor(void);     /* rate-limited flush of shadow -> VGA + HW cursor */
void vga_flush(int force);      /* force=1: copy dirty rows now */
void vga_status(const char *left, const char *right);  /* row 0 status bar */

#endif
