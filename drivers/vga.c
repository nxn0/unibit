/* drivers/vga.c - the screen console. Two backends behind one text grid:
 *   VGA text mode at 0xB8000 (BIOS boot, QEMU -kernel), 80x25, hardware scroll
 *   linear framebuffer (UEFI GOP via GRUB multiboot2), cells drawn with an
 *   8x16 CP437 font; the grid is as large as the screen allows
 *  row 0     : status bar (model, telemetry)
 *  rows 1..  : scrolling terminal with a cursor
 */
#include "vga.h"
#include "../arch/x86_64/cpu.h"
#include "../arch/x86_64/paging.h"
#include "../kernel/lib.h"

extern const uint8_t g_font8x16[256 * 16];

static volatile uint16_t *const VGA = (volatile uint16_t *)0xB8000;
/* RAM shadow of the visible screen. All drawing goes here; dirty rows are
 * copied out by vga_flush(), rate-limited while text streams. Under KVM every
 * access to VGA memory is a VM exit; on a framebuffer each cell is 128+ pixels.
 *
 * Text mode scrolls in hardware: the 32 KiB text window at 0xB8000 holds ~200
 * rows, and the CRTC start address selects which 25 are shown. A scroll only
 * moves g_base down one row, so the flush writes the new bottom row plus the
 * status bar at its new place (160 cells) instead of all 2000. When the window
 * reaches the end of VGA memory it wraps to 0 and the screen is redrawn once.
 *
 * The framebuffer keeps g_drawn[], what each cell on screen currently shows,
 * and redraws only cells whose value changed. */
#define VGA_MEM_CELLS (0x8000 / 2)
#define MAX_COLS 256
#define MAX_ROWS 96
static int g_cols = VGA_COLS, g_rows = VGA_ROWS;
static uint16_t g_shadow[MAX_COLS * MAX_ROWS];
static uint8_t g_dirty[MAX_ROWS];   /* row r differs from the screen */
static int g_any_dirty;
static int g_pending_scroll;    /* scrolls done in the shadow but not yet on screen */
static int g_base;              /* VGA memory cell shown at the top-left (CRTC start) */
static uint64_t g_last_flush;
static int g_row = 1, g_col;
static int g_cur_pos = -1;      /* last cursor cell shown (text: CRTC address) */
static uint8_t g_attr = 0x07;
static uint32_t g_utf_cp;
static int g_utf_need;

/* framebuffer backend */
static struct {
    int on;
    uint8_t *base;
    uint32_t pitch, w, h, bpp, scale;
    uint32_t pal[16];
    int x0, y0;                 /* grid origin (centred) */
} g_fb;
static uint16_t g_drawn[MAX_COLS * MAX_ROWS];
static char g_desc[64] = "VGA text 80x25";

static inline void mark_row(int r)
{
    g_dirty[r] = 1;
    g_any_dirty = 1;
}

static inline void cell(int i, uint16_t v)
{
    if (g_shadow[i] != v) {
        g_shadow[i] = v;
        mark_row(i / g_cols);
    }
}

/* ------------------------------------------------------------------------ */
/* framebuffer drawing */

static uint32_t rgb(uint32_t r, uint32_t g, uint32_t b, const vga_fb_t *f)
{
    uint32_t v = 0;
    v |= (r >> (8 - f->red_size)) << f->red_pos;
    v |= (g >> (8 - f->green_size)) << f->green_pos;
    v |= (b >> (8 - f->blue_size)) << f->blue_pos;
    return v;
}

static inline void put_px(uint8_t *p, uint32_t v)
{
    switch (g_fb.bpp) {
    case 32: *(volatile uint32_t *)p = v; break;
    case 24: p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); break;
    case 16: *(volatile uint16_t *)p = (uint16_t)v; break;
    default: break;
    }
}

static void draw_cell(int r, int c, uint16_t v, int cursor)
{
    const uint8_t *gl = &g_font8x16[(v & 0xFF) * 16];
    uint32_t fg = g_fb.pal[(v >> 8) & 0xF], bg = g_fb.pal[(v >> 12) & 0xF];
    uint32_t s = g_fb.scale, bpp = g_fb.bpp / 8;
    uint8_t *row = g_fb.base + (uint64_t)(g_fb.y0 + r * 16 * s) * g_fb.pitch +
                   (uint64_t)(g_fb.x0 + c * 8 * s) * bpp;
    for (int y = 0; y < 16; y++) {
        uint8_t bits = gl[y];
        if (cursor && y >= 14)
            bits = 0xFF;
        for (uint32_t sy = 0; sy < s; sy++, row += g_fb.pitch) {
            if (bpp == 4 && s == 1) {
                volatile uint32_t *p = (volatile uint32_t *)row;
                for (int x = 0; x < 8; x++)
                    p[x] = (bits & (0x80 >> x)) ? fg : bg;
            } else {
                uint8_t *p = row;
                for (int x = 0; x < 8; x++)
                    for (uint32_t sx = 0; sx < s; sx++, p += bpp)
                        put_px(p, (bits & (0x80 >> x)) ? fg : bg);
            }
        }
    }
}

int vga_use_framebuffer(const vga_fb_t *f)
{
    if (!f || !f->addr || f->type != 1 || !f->width || !f->height ||
        (f->bpp != 32 && f->bpp != 24 && f->bpp != 16))
        return -1;
    /* write-combining: a full redraw is ~4 MB of stores; uncached that is
     * ~100 ms. This also maps a framebuffer above the boot identity map. */
    if (page_set_type(f->addr, (uint64_t)f->pitch * f->height, MEM_WC))
        return -1;
    g_fb.base = (uint8_t *)(uintptr_t)f->addr;
    g_fb.pitch = f->pitch;
    g_fb.w = f->width;
    g_fb.h = f->height;
    g_fb.bpp = f->bpp;
    g_fb.scale = f->width >= 2400 && f->height >= 1400 ? 2 : 1;
    static const uint8_t vga_rgb[16][3] = {
        {0, 0, 0}, {0, 0, 170}, {0, 170, 0}, {0, 170, 170}, {170, 0, 0}, {170, 0, 170},
        {170, 85, 0}, {170, 170, 170}, {85, 85, 85}, {85, 85, 255}, {85, 255, 85},
        {85, 255, 255}, {255, 85, 85}, {255, 85, 255}, {255, 255, 85}, {255, 255, 255},
    };
    for (int i = 0; i < 16; i++)
        g_fb.pal[i] = rgb(vga_rgb[i][0], vga_rgb[i][1], vga_rgb[i][2], f);
    int cols = (int)(f->width / (8 * g_fb.scale)), rows = (int)(f->height / (16 * g_fb.scale));
    g_cols = cols > MAX_COLS ? MAX_COLS : cols;
    g_rows = rows > MAX_ROWS ? MAX_ROWS : rows;
    g_fb.x0 = (int)(f->width - (uint32_t)g_cols * 8 * g_fb.scale) / 2;
    g_fb.y0 = (int)(f->height - (uint32_t)g_rows * 16 * g_fb.scale) / 2;
    /* black background everywhere, including the margins */
    for (uint32_t y = 0; y < f->height; y++)
        for (uint32_t x = 0; x < f->width; x++)
            put_px(g_fb.base + (uint64_t)y * f->pitch + (uint64_t)x * (f->bpp / 8), g_fb.pal[0]);
    for (int i = 0; i < MAX_COLS * MAX_ROWS; i++)
        g_drawn[i] = 0xFFFF;
    g_fb.on = 1;
    k_snprintf(g_desc, sizeof(g_desc), "framebuffer %ux%ux%u, %dx%d text", f->width, f->height,
              f->bpp, g_cols, g_rows);
    vga_clear();
    for (int r = 0; r < g_rows; r++)
        mark_row(r);
    return 0;
}

const char *vga_describe(void) { return g_desc; }
int vga_cols(void) { return g_cols; }

/* ------------------------------------------------------------------------ */

/* CRTC cursor writes are 4 port I/Os; callers batch them via vga_sync_cursor() */
static void cursor_update(void)
{
    if (g_fb.on) {
        int pos = g_row * g_cols + g_col;
        if (pos == g_cur_pos)
            return;
        if (g_cur_pos >= 0)
            draw_cell(g_cur_pos / g_cols, g_cur_pos % g_cols, g_shadow[g_cur_pos], 0);
        g_cur_pos = pos;
        draw_cell(g_row, g_col, g_shadow[pos], 1);
        return;
    }
    int pos = g_base + g_row * g_cols + g_col;
    if (pos == g_cur_pos)
        return;
    g_cur_pos = pos;
    outb(0x3D4, 0x0F);
    outb(0x3D5, (uint8_t)(pos & 0xFF));
    outb(0x3D4, 0x0E);
    outb(0x3D5, (uint8_t)(pos >> 8));
}

void vga_init(void)
{
    if (g_fb.on)
        return;
    /* enable cursor, scanlines 13-15 (underline-ish block) */
    outb(0x3D4, 0x0A);
    outb(0x3D5, (uint8_t)((inb(0x3D5) & 0xC0) | 13));
    outb(0x3D4, 0x0B);
    outb(0x3D5, (uint8_t)((inb(0x3D5) & 0xE0) | 15));
    /* the loader may have left the display scrolled: start at cell 0 */
    outb(0x3D4, 0x0C);
    outb(0x3D5, 0);
    outb(0x3D4, 0x0D);
    outb(0x3D5, 0);
    for (int r = 0; r < g_rows; r++)
        mark_row(r);
    vga_clear();
}

void vga_clear(void)
{
    for (int i = g_cols; i < g_cols * g_rows; i++)
        cell(i, (uint16_t)(0x07 << 8 | ' '));
    g_row = 1;
    g_col = 0;
    cursor_update();
}

void vga_set_attr(uint8_t attr) { g_attr = attr; }

static void scroll(void)
{
    /* shift text rows 1.. up in RAM; in text mode their dirty bits move with
     * them, since the hardware scroll moves what's already in VGA memory the
     * same way. The framebuffer compares cells, so every row is a candidate. */
    memmove(&g_shadow[g_cols], &g_shadow[2 * g_cols],
            sizeof(uint16_t) * (size_t)(g_rows - 2) * (size_t)g_cols);
    for (int c = 0; c < g_cols; c++)
        g_shadow[(g_rows - 1) * g_cols + c] = (uint16_t)(g_attr << 8 | ' ');
    if (g_fb.on) {
        for (int r = 1; r < g_rows; r++)
            g_dirty[r] = 1;
    } else {
        for (int r = 1; r < g_rows - 1; r++)
            g_dirty[r] = g_dirty[r + 1];
        g_dirty[g_rows - 1] = 1;
        g_pending_scroll++;
    }
    g_any_dirty = 1;
    g_row = g_rows - 1;
}

static void newline(void)
{
    g_col = 0;
    if (++g_row >= g_rows)
        scroll();
}

static void put_glyph(uint8_t ch)
{
    cell(g_row * g_cols + g_col, (uint16_t)(g_attr << 8 | ch));
    if (++g_col >= g_cols)
        newline();
}

/* map a Unicode code point to CP437 (0 = unknown) */
static uint8_t cp437(uint32_t cp)
{
    switch (cp) {
    case 0x2018: case 0x2019: case 0x201B: case 0x2032: return '\'';
    case 0x201C: case 0x201D: case 0x201E: case 0x2033: return '"';
    case 0x2013: case 0x2014: case 0x2212: return '-';
    case 0x2026: return 0xFE;   /* rendered as a small block for ellipsis */
    case 0x00E9: return 0x82;   case 0x00E8: return 0x8A;
    case 0x00E0: return 0x85;   case 0x00E2: return 0x83;
    case 0x00E7: return 0x87;   case 0x00EA: return 0x88;
    case 0x00EF: return 0x8B;   case 0x00F1: return 0xA4;
    case 0x00F6: return 0x94;   case 0x00FC: return 0x81;
    case 0x00E4: return 0x84;   case 0x00C9: return 0x90;
    case 0x00B0: return 0xF8;   case 0x00B7: case 0x2022: return 0xF9;
    case 0x00A3: return 0x9C;   case 0x00BF: return 0xA8;
    case 0x00A1: return 0xAD;   case 0x00AB: return 0xAE;
    case 0x00BB: return 0xAF;   case 0x00DF: return 0xE1;
    case 0x03C0: return 0xE3;   case 0x2192: return 0x1A;
    case 0x2190: return 0x1B;   case 0x2588: return 0xDB;
    case 0x2500: return 0xC4;   case 0x2502: return 0xB3;
    case 0x256D: case 0x250C: return 0xDA;
    case 0x256E: case 0x2510: return 0xBF;
    case 0x2570: case 0x2514: case 0x23BF: return 0xC0;
    case 0x256F: case 0x2518: return 0xD9;
    case 0x25CF: case 0x23FA: return 0x07;
    case 0x273B: case 0x2731: return '*';
    case 0x276F: case 0x203A: return '>';
    case 0x2713: case 0x2714: return 0xFB;
    default: return 0;
    }
}

void vga_putc(char c)
{
    uint8_t b = (uint8_t)c;
    if (g_utf_need) {
        if ((b & 0xC0) == 0x80) {
            g_utf_cp = (g_utf_cp << 6) | (b & 0x3F);
            if (--g_utf_need == 0) {
                uint8_t g = cp437(g_utf_cp);
                if (g == 0xFE) {
                    put_glyph('.'); put_glyph('.'); put_glyph('.');
                } else {
                    put_glyph(g ? g : '?');
                }
            }
            return;
        }
        g_utf_need = 0;     /* malformed: fall through and print byte */
    }
    if (b >= 0xC0) {
        g_utf_need = b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : 1;
        g_utf_cp = b & (b >= 0xF0 ? 0x07 : b >= 0xE0 ? 0x0F : 0x1F);
        return;
    }
    if (b >= 0x80)
        return;
    switch (c) {
    case '\n':
        newline();
        break;
    case '\r':
        g_col = 0;
        break;
    case '\b':
        if (g_col > 0) {
            g_col--;
        } else if (g_row > 1) {
            g_row--;
            g_col = g_cols - 1;
        }
        cell(g_row * g_cols + g_col, (uint16_t)(g_attr << 8 | ' '));
        break;
    case '\t':
        do
            put_glyph(' ');
        while (g_col & 3);
        break;
    default:
        if (b >= 0x20)
            put_glyph(b);
        break;
    }
}

static void flush_fb(void)
{
    /* the cursor cell is drawn by cursor_update(); forget it so it repaints */
    if (g_cur_pos >= 0) {
        g_drawn[g_cur_pos] = 0xFFFF;
        g_dirty[g_cur_pos / g_cols] = 1;
        g_cur_pos = -1;
    }
    for (int r = 0; r < g_rows; r++) {
        if (!g_dirty[r])
            continue;
        g_dirty[r] = 0;
        for (int c = 0; c < g_cols; c++) {
            int i = r * g_cols + c;
            if (g_drawn[i] != g_shadow[i]) {
                g_drawn[i] = g_shadow[i];
                draw_cell(r, c, g_shadow[i], 0);
            }
        }
    }
}

void vga_flush(int force)
{
    if (!g_any_dirty && !force) {
        cursor_update();
        return;
    }
    uint64_t now = rdtsc();
    /* ~30 Hz while streaming; g_tsc_hz is 0 before calibration -> always flush */
    if (!force && g_tsc_hz && now - g_last_flush < g_tsc_hz / 30)
        return;
    g_last_flush = now;
    g_any_dirty = 0;
    if (g_fb.on) {
        flush_fb();
        cursor_update();
        return;
    }
    int moved = 0;
    if (g_pending_scroll) {
        if (g_pending_scroll >= g_rows - 1) {
            for (int r = 0; r < g_rows; r++)    /* whole screen is new: no point moving */
                g_dirty[r] = 1;
        } else {
            g_base += g_pending_scroll * g_cols;
            if (g_base + g_rows * g_cols > VGA_MEM_CELLS) {
                g_base = 0;             /* wrap: redraw once at the start */
                for (int r = 0; r < g_rows; r++)
                    g_dirty[r] = 1;
            }
            g_dirty[0] = 1;             /* status bar follows the window */
            moved = 1;
        }
        g_pending_scroll = 0;
    }
    /* text rows first, then flip the start address, then the status bar, so a
     * frame caught mid-flush shows at worst a stale status line */
    for (int r = 1; r < g_rows; r++)
        if (g_dirty[r]) {
            g_dirty[r] = 0;
            for (int c = 0; c < g_cols; c++)
                VGA[g_base + r * g_cols + c] = g_shadow[r * g_cols + c];
        }
    if (moved) {
        outb(0x3D4, 0x0C);
        outb(0x3D5, (uint8_t)(g_base >> 8));
        outb(0x3D4, 0x0D);
        outb(0x3D5, (uint8_t)(g_base & 0xFF));
    }
    if (g_dirty[0]) {
        g_dirty[0] = 0;
        for (int c = 0; c < g_cols; c++)
            VGA[g_base + c] = g_shadow[c];
    }
    cursor_update();
}

void vga_sync_cursor(void) { vga_flush(0); }

void vga_status(const char *left, const char *right)
{
    const uint8_t attr = 0x70;  /* black on light grey */
    int ll = (int)strlen(left), rl = right ? (int)strlen(right) : 0;
    if (rl > g_cols - 1)
        rl = g_cols - 1;
    if (ll > g_cols - rl - 2)       /* never let the left part overlap */
        ll = g_cols - rl - 2;
    for (int c = 0; c < g_cols; c++) {
        char ch = ' ';
        if (c < ll)
            ch = left[c];
        else if (right && c >= g_cols - rl - 1 && c < g_cols - 1)
            ch = right[c - (g_cols - rl - 1)];
        cell(c, (uint16_t)(attr << 8 | (uint8_t)ch));
    }
}
