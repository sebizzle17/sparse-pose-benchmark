/*******************************************************************
* custom_board.h
*
* This header file defines the pinout we want to Assign to the MCU. It reflects the PCB design of the TapID mainboard v3
* Enable the CUSTOM_BOARD flag in the Makefile to make sure the compiler uses this file and not on the default developement board ones
*******************************************************************/

#ifndef TAPID_31_BOARD_H
#define TAPID_31_BOARD_H


#ifdef __cplusplus
extern "C" {
#endif

#include "nrf_gpio.h"

#define LEDS_NUMBER    3
#define LEDS_ACTIVE_STATE 0

// #define LED_R          NRF_GPIO_PIN_MAP(0,13)
// #define LED_G          NRF_GPIO_PIN_MAP(0,14)
// #define LED_B          NRF_GPIO_PIN_MAP(0,15)

#define LED_R          NRF_GPIO_PIN_MAP(0,22)
#define LED_G          NRF_GPIO_PIN_MAP(0,23)
#define LED_B          NRF_GPIO_PIN_MAP(0,24)

#define LED_0          LED_B
#define LED_1          LED_G
#define LED_2          LED_R

#define LEDS_INV_MASK  LEDS_MASK

// We probably do not need these, need to look into the BSP code to remove them.
#define LEDS_LIST { LED_0, LED_1, LED_2}

#define BSP_LED_0      LED_0
#define BSP_LED_1      LED_1
#define BSP_LED_2      LED_2

// Same here, dig in the DSP function to see what the button does
#define BUTTONS_NUMBER          1
#define BUTTONS_ACTIVE_STATE    0

#define BUTTON_0                NRF_GPIO_PIN_MAP(0,4)
#define BUTTON_PULL             NRF_GPIO_PIN_PULLUP
#define BUTTONS_LIST            { BUTTON_0 }

#define BSP_BUTTON_0            BUTTON_0

// SPI0  pinout
#define SPI0_SCK_PIN             NRF_GPIO_PIN_MAP(0,15)  // SPI clock GPIO pin number.
#define SPI0_MOSI_PIN            NRF_GPIO_PIN_MAP(0,14)  // SPI Master Out Slave In GPIO pin number.
#define SPI0_MISO_PIN            NRF_GPIO_PIN_MAP(0,13)  // SPI Master In Slave Out GPIO pin number.

// SPI0  sensors
#define IMU0_SS_PIN              NRF_GPIO_PIN_MAP(0,27)  // IMU SS PIN, SPI0
#define IMU0_INT_PIN             NRF_GPIO_PIN_MAP(1,12)  // IMU INT PIN

#define MAG_SS_PIN               NRF_GPIO_PIN_MAP(0,26)  // MAG SS PIN, SPI0
#define MAG_INT_PIN              NRF_GPIO_PIN_MAP(0,25)  // MAG INT PIN

#define BARO_SS_PIN              NRF_GPIO_PIN_MAP(1,11)  // BARO SS PIN, SPI0
#define BARO_INT_PIN             NRF_GPIO_PIN_MAP(0,6)   // BARO INT PIN

// SPI1  pinout
#define SPI1_SCK_PIN             NRF_GPIO_PIN_MAP(0,12)
#define SPI1_MOSI_PIN            NRF_GPIO_PIN_MAP(0,20)  // SPI Master Out Slave In GPIO pin number
#define SPI1_MISO_PIN            NRF_GPIO_PIN_MAP(0,19)  // SPI Master In Slave Out GPIO pin number

// Unused peripherals
#define UART_RX_PIN              NRF_GPIO_PIN_MAP(0,9)
#define UART_TX_PIN              NRF_GPIO_PIN_MAP(0,8)
#define HWFC                     false

#define I2C_SCL_PIN             NRF_GPIO_PIN_MAP(0,10)
#define I2C_SDA_PIN             NRF_GPIO_PIN_MAP(0,11)

#define I2S_SCK_PIN             NRF_GPIO_PIN_MAP(0,21)
#define I2S_LRCK_PIN            NRF_GPIO_PIN_MAP(0,17)
#define I2S_SDOUT_PIN           NRF_GPIO_PIN_MAP(0,16)

#define PDM_DATA_PIN            NRF_GPIO_PIN_MAP(1,13)
#define PDM_CLK_PIN             NRF_GPIO_PIN_MAP(0,3)

// Power
#define VBAT_SENSE_PIN          NRF_GPIO_PIN_MAP(0,28)

// spare pins
#define GPIO_0_PIN              NRF_GPIO_PIN_MAP(1,9)
#define GPIO_1_PIN              NRF_GPIO_PIN_MAP(1,10)
#define GPIO_2_PIN              NRF_GPIO_PIN_MAP(0,2)

#define ADC_0_PIN               NRF_GPIO_PIN_MAP(0,29)
#define ADC_1_PIN               NRF_GPIO_PIN_MAP(0,30)
#define ADC_2_PIN               NRF_GPIO_PIN_MAP(0,31)

#define EXT1_SS_PIN             NRF_GPIO_PIN_MAP(0,7)
#define EXT2_SS_PIN             NRF_GPIO_PIN_MAP(1,15)
#define EXT3_SS_PIN             NRF_GPIO_PIN_MAP(0,5)
#define EXT4_SS_PIN             NRF_GPIO_PIN_MAP(1,14)



// SPI1  sensors
#define UWB_SS_PIN               EXT1_SS_PIN // SPI 1
#define UWB_INT_PIN              GPIO_0_PIN
#define UWB_RST_PIN              GPIO_1_PIN

#ifdef __cplusplus

}
#endif


#endif // TAPID_31_BOARD_H