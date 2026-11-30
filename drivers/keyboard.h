/* drivers/keyboard.h - polled PS/2 keyboard (scancode set 1) */
#ifndef UNIBIT_KEYBOARD_H
#define UNIBIT_KEYBOARD_H

void kbd_init(void);
int  kbd_getc(void);    /* ASCII (incl. '\n', '\b', 0x03 for Ctrl-C, 0x1B Esc) or -1 */

#endif
