/*! ----------------------------------------------------------------------------
 * @file    port.c
 * @brief   HW specific definitions and functions for portability
 *
 * @attention
 *
 * Copyright 2016 (c) DecaWave Ltd, Dublin, Ireland.
 * Copyright 2019 (c) Frederic Mes, RTLOC.
 * Copyright 2021 (c) Callender-Consulting, LLC
 *
 * All rights reserved.
 *
 * @author DecaWave
 */

/* SDK includes*/
#include "nrf_gpio.h"
#include "nrf_delay.h"
#include "nrf_drv_gpiote.h"

/* Project includes */
#include "custom_board.h"
#include "../../../main.h"
#include "../../SPI_driver/spi.h"
#include "../../Common/common.h"

#include "deca_device_api.h"

/*******************************************************************************
    LOCAL MACRO DEFINITIONS
*******************************************************************************/
// TODO: use a speacial spi buffer t copy the data into before sending? 

/*******************************************************************************
    LOCAL TYPE DEFINITIONS
*******************************************************************************/

/*******************************************************************************
    LOCAL FUNCTION PROTOTYPES
*******************************************************************************/

int writetospi(uint16_t headerLength, const uint8_t *headerBuffer, uint16_t bodyLength, const uint8_t *bodyBuffer)
{
    int8_t ret = uwb_spi_write(UWB_SS_PIN,  headerLength, headerBuffer,  bodyLength, bodyBuffer);
    return ret;
}

int readfromspi(uint16_t headerLength, const uint8_t *headerBuffer, uint16_t readLength, uint8_t *readBuffer)
{   
    int8_t ret = uwb_spi_read(UWB_SS_PIN,  headerLength, headerBuffer,  readLength,  readBuffer);
    return ret;
}

int writetospiwithcrc(uint16_t headerLength, const uint8_t *headerBuffer, 
                      uint16_t bodyLength, const uint8_t *bodyBuffer, uint8_t crc8)
{
    // add crc8 at the end of the tc buffer
    int8_t ret = uwb_spi_write_crc(UWB_SS_PIN, headerLength, headerBuffer,  bodyLength, bodyBuffer, crc8);
    return ret;
}

void deca_sleep(unsigned int time_ms)
{
    nrf_delay_ms(time_ms);
}

void deca_usleep(unsigned long time_us)
{
    nrf_delay_us(time_us);
}


// /* DW3000 IRQ handler definition. */

// /*! ---------------------------------------------------------------------------
//  * @fn port_set_dwic_isr()
//  *
//  * @brief This function is used to install the handling function for DW3000 IRQ.
//  *
//  * NOTE:
//  *
//  * @param deca_isr function pointer to DW3000 interrupt handler to install
//  *
//  * @return none
//  */
// void port_set_dwic_isr(port_deca_isr_t deca_isr)
// {
//     if (irq_dev == NULL) {
//         LOG_INF("Configure IRQ on port \"%s\" pin %d", IRQ_GPIO_PORT, IRQ_GPIO_PIN);
//         irq_dev = device_get_binding(IRQ_GPIO_PORT);
//         if (!irq_dev) {
//             LOG_ERR("error: \"%s\" not found", IRQ_GPIO_PORT);
//             return;
//         }
//     }

//     LOG_INF("Configure IRQ pin");

//     /* Decawave interrupt */
//     gpio_pin_configure(irq_dev, IRQ_GPIO_PIN, (GPIO_INPUT | IRQ_GPIO_FLAGS));

//     gpio_init_callback(&gpio_cb, (gpio_callback_handler_t)(deca_isr), BIT(IRQ_GPIO_PIN));

//     gpio_add_callback(irq_dev, &gpio_cb);

//     gpio_pin_interrupt_configure(irq_dev, IRQ_GPIO_PIN, GPIO_INT_EDGE_RISING);
// }

// /****************************************************************************//**
//  *
//  *******************************************************************************/