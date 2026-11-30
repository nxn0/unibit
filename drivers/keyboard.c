/* drivers/keyboard.c - polled i8042 PS/2 keyboard, scancode set 1 */
#include "keyboard.h"
#include "../arch/x86_64/cpu.h"

static const char g_map[128] = {
    0, 0x1B, '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '-', '=', '\b',
    '\t', 'q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p', '[', ']', '\n',
    0, 'a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l', ';', '\'', '`',
    0, '\\', 'z', 'x', 'c', 'v', 'b', 'n', 'm', ',', '.', '/', 0,
    '*', 0, ' ',
};
static const char g_map_shift[128] = {
    0, 0x1B, '!', '@', '#', '$', '%', '^', '&', '*', '(', ')', '_', '+', '\b',
    '\t', 'Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P', '{', '}', '\n',
    0, 'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L', ':', '"', '~',
    0, '|', 'Z', 'X', 'C', 'V', 'B', 'N', 'M', '<', '>', '?', 0,
    '*', 0, ' ',
};

static int g_shift, g_ctrl, g_caps, g_ext;

void kbd_init(void)
{
    /* flush any pending bytes from the controller */
    for (int i = 0; i < 64 && (inb(0x64) & 1); i++)
        (void)inb(0x60);
}

int kbd_getc(void)
{
    uint8_t st = inb(0x64);
    if (!(st & 0x01))
        return -1;
    uint8_t sc = inb(0x60);
    if (st & 0x20)          /* auxiliary (mouse) byte */
        return -1;
    if (sc == 0xE0) {
        g_ext = 1;
        return -1;
    }
    int ext = g_ext;
    g_ext = 0;
    int release = sc & 0x80;
    sc &= 0x7F;
    if (sc == 0x2A || sc == 0x36) {
        g_shift = !release;
        return -1;
    }
    if (sc == 0x1D) {
        g_ctrl = !release;
        return -1;
    }
    if (sc == 0x3A && !release) {
        g_caps ^= 1;
        return -1;
    }
    if (release)
        return -1;
    if (ext) {
        if (sc == 0x1C)
            return '\n';    /* keypad enter */
        return -1;          /* arrows etc. ignored */
    }
    char c = g_shift ? g_map_shift[sc] : g_map[sc];
    if (!c)
        return -1;
    if (g_caps && c >= 'a' && c <= 'z' && !g_shift)
        c = (char)(c - 32);
    else if (g_caps && c >= 'A' && c <= 'Z' && g_shift)
        c = (char)(c + 32);
    if (g_ctrl) {
        if (c == 'c' || c == 'C')
            return 0x03;
        if (c == 'u' || c == 'U')
            return 0x15;
        if (c == 'l' || c == 'L')
            return 0x0C;
    }
    return c;
}
