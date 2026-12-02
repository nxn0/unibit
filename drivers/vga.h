/* drivers/vga.h - screen console: VGA text mode or a UEFI framebuffer, status bar + scroll region */
#ifndef UNIBIT_VGA_H
#define UNIBIT_VGA_H

#include <stdint.h>

#define VGA_COLS 80
#define VGA_ROWS 25

/* linear framebuffer described by the loader (multiboot2 tag 8) */
typedef struct {
    uint64_t addr;
    uint32_t pitch, width, height;
    uint8_t bpp, type;              /* type 1 = direct RGB */
    uint8_t red_pos, red_size, green_pos, green_size, blue_pos, blue_size;
} vga_fb_t;

/* switch the console to a framebuffer (call before vga_init); 0 on success */
int  vga_use_framebuffer(const vga_fb_t *fb);
const char *vga_describe(void);
int  vga_cols(void);
void vga_init(void);
void vga_set_attr(uint8_t attr);
void vga_putc(char c);          /* UTF-8 aware; maps common glyphs to CP437 */
void vga_clear(void);
void vga_sync_cursor(void);     /* rate-limited flush of shadow -> VGA + HW cursor */
void vga_flush(int force);      /* force=1: copy dirty rows now */
void vga_status(const char *left, const char *right);  /* row 0 status bar */

#endif
