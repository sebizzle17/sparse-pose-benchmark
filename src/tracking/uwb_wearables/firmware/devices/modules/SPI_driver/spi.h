#ifndef SPI_DRIVER_H
#define SPI_DRIVER_H

#include "nrf_drv_spi.h"

void v_spi_init();
void v_spi_uninit();

void v_spi_uwb_set_slow();
void v_spi_uwb_set_fast();


int8_t spi_setrate_0(nrf_drv_spi_frequency_t rate );
int8_t spi_setrate_1(nrf_drv_spi_frequency_t rate );

int8_t spi_read_0(uint8_t cs_pin, uint8_t *reg_addr, uint8_t addr_len, uint8_t *reg_data, uint8_t length);
int8_t spi_write_0(uint8_t cs_pin, uint8_t *reg_addr, uint8_t addr_len, uint8_t *reg_data, uint8_t length);

int8_t spi_read_1(uint8_t cs_pin, uint8_t *reg_addr, uint8_t addr_len, uint8_t *reg_data, uint8_t length);
int8_t spi_write_1(uint8_t cs_pin, uint8_t *reg_addr, uint8_t addr_len, uint8_t *reg_data, uint8_t length);

int8_t uwb_spi_read(uint8_t cs_pin, uint16_t headerLength, const uint8_t * headerBuffer, uint16_t readLength, uint8_t * readBuffer);
int8_t uwb_spi_write(uint8_t cs_pin,uint16_t headerLength,const uint8_t * headerBuffer,uint16_t bodyLength,const uint8_t * bodyBuffer);
int8_t uwb_spi_write_crc(uint8_t cs_pin, uint16_t headerLength, const uint8_t * headerBuffer, uint16_t bodyLength, const uint8_t * bodyBuffer, uint8_t crc8);

#endif /* SPI_DRIVER_H */