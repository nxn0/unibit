/* drivers/serial.h - COM1 UART */
#ifndef UNIBIT_SERIAL_H
#define UNIBIT_SERIAL_H

int  serial_init(void);
int  serial_present(void);
void serial_putc(char c);
void serial_write(const char *s);
int  serial_getc(void);     /* -1 when no byte available */

#endif
