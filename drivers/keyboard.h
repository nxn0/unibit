/* drivers/keyboard.h - polled PS/2 keyboard (scancode set 1) */
#ifndef UNIBIT_KEYBOARD_H
#define UNIBIT_KEYBOARD_H

void kbd_init(void);
int  kbd_getc(void);    /* ASCII (incl. '\n', '\b', 0x03 for Ctrl-C, 0x1B Esc) or -1 */

/* USB HID keyboard (drivers/usbkbd.c): registered with the USB stack at
 * kbd_init(); kbd_getc() reads it too */
void usbkbd_register(void);
int  usbkbd_getc(void);

#endif
