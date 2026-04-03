#ifndef BLE_H
#define BLE_H


void v_ble_init(void);
void v_ble_send(uint8_t *data, uint16_t length);
void v_disable_ble(void);
int8_t i8_ble_get_rssi(void);

#endif /* BLE_H */
