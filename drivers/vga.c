/* drivers/vga.c - VGA text mode console at 0xB8000
 *  row 0     : status bar (model, telemetry)
 *  rows 1-24 : scrolling terminal with hardware cursor
 */
#include "vga.h"
#include "../arch/x86_64/cpu.h"
#include "../kernel/lib.h"

static volatile uint16_t *const VGA = (volatile uint16_t *)0xB8000;
/* RAM shadow of the visible screen. All drawing goes here; dirty rows are
 * copied to VGA memory by vga_flush(), rate-limited while text streams. Under
 * KVM every access to VGA memory is a VM exit.
 *
 * Scrolling is done in hardware: the 32 KiB text window at 0xB8000 holds ~200
 * rows, and the CRTC start address selects which 25 are shown. A scroll only
 * moves g_base down one row, so the flush writes the new bottom row plus the
 * status bar at its new place (160 cells) instead of all 2000. When the window
 * reaches the end of VGA memory it wraps to 0 and the screen is redrawn once. */
#define VGA_MEM_CELLS (0x8000 / 2)
#define ROW_MASK(r)   (1u << (r))
#define ALL_ROWS      ((1u << VGA_ROWS) - 1)
static uint16_t g_shadow[VGA_COLS * VGA_ROWS];
static uint32_t g_dirty;        /* bit r = logical row r differs from VGA memory */
static int g_pending_scroll;    /* scrolls done in the shadow but not yet on screen */
static int g_base;              /* VGA memory cell shown at the top-left (CRTC start) */
static uint64_t g_last_flush;
static int g_row = 1, g_col;
static int g_cur_pos = -1;      /* last cursor address programmed into the CRTC */
static uint8_t g_attr = 0x07;
static uint32_t g_utf_cp;
static int g_utf_need;

static inline void cell(int i, uint16_t v)
{
    if (g_shadow[i] != v) {
        g_shadow[i] = v;
        g_dirty |= 1u << (i / VGA_COLS);
    }
}

/* CRTC cursor writes are 4 port I/Os; callers batch them via vga_sync_cursor() */
static void cursor_update(void)
{
    int pos = g_base + g_row * VGA_COLS + g_col;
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
    g_dirty = ALL_ROWS;
    vga_clear();
}

void vga_clear(void)
{
    for (int i = VGA_COLS; i < VGA_COLS * VGA_ROWS; i++)
        cell(i, (uint16_t)(0x07 << 8 | ' '));
    g_row = 1;
    g_col = 0;
    cursor_update();
}

void vga_set_attr(uint8_t attr) { g_attr = attr; }

static void scroll(void)
{
    /* shift text rows 1..24 up in RAM; their dirty bits move with them, since
     * the hardware scroll moves what's already in VGA memory the same way */
    memmove(&g_shadow[VGA_COLS], &g_shadow[2 * VGA_COLS],
            sizeof(uint16_t) * (VGA_ROWS - 2) * VGA_COLS);
    for (int c = 0; c < VGA_COLS; c++)
        g_shadow[(VGA_ROWS - 1) * VGA_COLS + c] = (uint16_t)(g_attr << 8 | ' ');
    g_dirty = (g_dirty & ROW_MASK(0)) | ((g_dirty >> 1) & ~ROW_MASK(0)) | ROW_MASK(VGA_ROWS - 1);
    g_pending_scroll++;
    g_row = VGA_ROWS - 1;
}

static void newline(void)
{
    g_col = 0;
    if (++g_row >= VGA_ROWS)
        scroll();
}

static void put_glyph(uint8_t ch)
{
    cell(g_row * VGA_COLS + g_col, (uint16_t)(g_attr << 8 | ch));
    if (++g_col >= VGA_COLS)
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
            g_col = VGA_COLS - 1;
        }
        cell(g_row * VGA_COLS + g_col, (uint16_t)(g_attr << 8 | ' '));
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

void vga_flush(int force)
{
    if (!g_dirty && !force) {
        cursor_update();
        return;
    }
    uint64_t now = rdtsc();
    /* ~30 Hz while streaming; g_tsc_hz is 0 before calibration -> always flush */
    if (!force && g_tsc_hz && now - g_last_flush < g_tsc_hz / 30)
        return;
    g_last_flush = now;
    int moved = 0;
    if (g_pending_scroll) {
        if (g_pending_scroll >= VGA_ROWS - 1) {
            g_dirty = ALL_ROWS;         /* whole screen is new: no point moving */
        } else {
            g_base += g_pending_scroll * VGA_COLS;
            if (g_base + VGA_ROWS * VGA_COLS > VGA_MEM_CELLS) {
                g_base = 0;             /* wrap: redraw once at the start */
                g_dirty = ALL_ROWS;
            }
            g_dirty |= ROW_MASK(0);     /* status bar follows the window */
            moved = 1;
        }
        g_pending_scroll = 0;
    }
    /* text rows first, then flip the start address, then the status bar, so a
     * frame caught mid-flush shows at worst a stale status line */
    for (int r = 1; r < VGA_ROWS; r++)
        if (g_dirty & ROW_MASK(r))
            for (int c = 0; c < VGA_COLS; c++)
                VGA[g_base + r * VGA_COLS + c] = g_shadow[r * VGA_COLS + c];
    if (moved) {
        outb(0x3D4, 0x0C);
        outb(0x3D5, (uint8_t)(g_base >> 8));
        outb(0x3D4, 0x0D);
        outb(0x3D5, (uint8_t)(g_base & 0xFF));
    }
    if (g_dirty & ROW_MASK(0))
        for (int c = 0; c < VGA_COLS; c++)
            VGA[g_base + c] = g_shadow[c];
    g_dirty = 0;
    cursor_update();
}

void vga_sync_cursor(void) { vga_flush(0); }

void vga_status(const char *left, const char *right)
{
    const uint8_t attr = 0x70;  /* black on light grey */
    int ll = (int)strlen(left), rl = right ? (int)strlen(right) : 0;
    if (rl > VGA_COLS - 1)
        rl = VGA_COLS - 1;
    if (ll > VGA_COLS - rl - 2)     /* never let the left part overlap */
        ll = VGA_COLS - rl - 2;
    for (int c = 0; c < VGA_COLS; c++) {
        char ch = ' ';
        if (c < ll)
            ch = left[c];
        else if (right && c >= VGA_COLS - rl - 1 && c < VGA_COLS - 1)
            ch = right[c - (VGA_COLS - rl - 1)];
        cell(c, (uint16_t)(attr << 8 | (uint8_t)ch));
    }
}
