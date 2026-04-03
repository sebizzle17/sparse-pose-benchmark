#ifndef USB_H
#define USB_H


void v_usb_init(void);
void v_usb_write(uint8_t* data, uint8_t length);
bool b_process_usb_queue();
#endif /* USB_H */
