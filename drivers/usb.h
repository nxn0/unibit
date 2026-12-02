/* drivers/usb.h - USB host stack: one xHCI controller, root-port devices,
 * polled. Class drivers (network tethering, HID keyboard) claim devices. */
#ifndef UNIBIT_USB_H
#define UNIBIT_USB_H

#include <stddef.h>
#include <stdint.h>

#define USB_MAX_DEVS 8

typedef struct usb_dev usb_dev_t;

typedef struct {
    const char *name;
    /* device is addressed and its device descriptor read: claim it (return 0)
     * by configuring it, or return -1 to let the next driver look */
    int  (*probe)(usb_dev_t *d);
    void (*disconnect)(usb_dev_t *d);
    /* an asynchronous transfer finished. code: 1 = success, 13 = short packet
     * (both carry data), anything else is an error; len = bytes transferred */
    void (*complete)(usb_dev_t *d, uint8_t ep, int tag, int code, uint32_t len);
} usb_driver_t;

struct usb_dev {
    int present;
    int slot, port, speed;          /* speed: 1 FS, 2 LS, 3 HS, 4 SS, 5 SS+ */
    uint16_t vid, pid;
    uint8_t dev_class, dev_sub, dev_proto, num_configs;
    uint16_t mps0;
    const usb_driver_t *drv;
    void *drv_data;
};

/* endpoint to configure: address (bit 7 = IN), type (2 bulk, 3 interrupt) */
typedef struct {
    uint8_t addr, type, interval;
    uint16_t mps;
    uint8_t burst;                  /* SuperSpeed companion bMaxBurst */
} usb_ep_t;

/* descriptor walking helpers */
#define USB_DT_DEVICE 1
#define USB_DT_CONFIG 2
#define USB_DT_STRING 3
#define USB_DT_INTERFACE 4
#define USB_DT_ENDPOINT 5
#define USB_DT_SS_EP_COMP 0x30
#define USB_DT_CS_INTERFACE 0x24

int  usb_init(void);            /* find + take over xHCI controllers; returns # found */
void usb_poll(void);            /* events, hot-plug; cheap when nothing happened */
int  usb_active(void);

/* synchronous control transfer; returns bytes transferred or < 0 */
int  usb_control(usb_dev_t *d, uint8_t reqtype, uint8_t req, uint16_t value, uint16_t index,
                 void *buf, uint16_t len, int timeout_ms);
int  usb_get_descriptor(usb_dev_t *d, uint8_t type, uint8_t index, uint16_t lang, void *buf,
                        uint16_t len);
/* read configuration `index` (all of wTotalLength) into buf; returns length or < 0 */
int  usb_get_config(usb_dev_t *d, int index, uint8_t *buf, int cap);
/* add endpoints (Configure Endpoint) then SET_CONFIGURATION cfg_value */
int  usb_configure(usb_dev_t *d, uint8_t cfg_value, const usb_ep_t *eps, int n);
int  usb_set_interface(usb_dev_t *d, uint8_t iface, uint8_t alt);
/* queue a bulk / interrupt transfer; completion arrives via drv->complete */
int  usb_submit(usb_dev_t *d, uint8_t ep, void *buf, uint32_t len, int tag);
/* ring an endpoint's doorbell again (re-polls a NAKed IN transfer; harmless
 * on hardware, needed by QEMU's xHCI which only retries on a doorbell) */
void usb_ep_kick(usb_dev_t *d, uint8_t ep);
/* free transfer slots on an endpoint ring */
int  usb_ep_room(usb_dev_t *d, uint8_t ep);

void usb_register(const usb_driver_t *drv);
/* offer devices that no driver claimed to the registered drivers again */
void usb_reprobe(void);
/* reset a halted endpoint and drop its queued transfers (not from complete()) */
int  usb_ep_recover(usb_dev_t *d, uint8_t ep);
void usb_info(void);            /* /usb: controllers, ports, devices */
void usb_delay_ms(int ms);      /* busy wait that keeps servicing events */

#endif
