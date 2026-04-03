#ifndef COMMON_H
#define COMMON_H

/*! CPP guard */
#ifdef __cplusplus
extern "C" {
#endif
#include "nrf_queue.h"

/*******************************************************************************
    MACRO DEFINITIONS
*******************************************************************************/
#define DATA_QUEUE_SIZE                  60

/*******************************************************************************
    TYPE DEFINITIONS
*******************************************************************************/
typedef enum
{
    DEVICE_STANDBY,
    DEVICE_CALIBRATION,
    DEVICE_STREAMING,
    DEVICE_ERROR
} device_state_t;

typedef struct __attribute__((__packed__)){
    uint8_t u8_data[55]; // buffer size that's large enough to account for escaped characters and the eol char;
    uint8_t u8_length;
} data_queue_t;

/*******************************************************************************
    EXPORTED VARIABLES
*******************************************************************************/
volatile bool b_Common_read_mag_flag;
volatile bool b_Common_ble_connected;
volatile bool b_Common_usb_connected;
volatile bool b_Common_blink_led_flag;
volatile bool b_Common_uwb_enabled;
volatile bool b_Common_uwb_master_tx_flag;
volatile uint32_t u32_last_imu_timestamp;

// #if BUILD_UWB_SLAVE
// //hello
// #define NOTHING
// #else
// voltile bool b_Common_uwb_master_tx_flag;
// #endif

volatile device_state_t e_Common_device_state;
extern const nrf_queue_t* p_to_data_queue;

/*******************************************************************************
    EXPORTED FUNCTIONS
*******************************************************************************/

/* watchdog */
void v_Common_watchdog_init(void);
void v_Common_feed_watchdog(void);

/* gpio */
void v_Common_gpio_init(void);
void v_Common_gpiote_init(void);

/* communication */
void v_Common_processCommand();
void v_Common_ReceiveByte(uint8_t u8_CommandByte);

/* timestamps */
uint32_t u32_Common_get_current_timerstamp(void);
uint32_t u32_Common_get_last_used_timestamp(void);

/* data encoding */
uint8_t u8_Common_HDLCFrame(uint8_t * pu8_data_to_frame, uint8_t u8_length, uint8_t * pu8_framed_data);


/*******************************************************************************
    GENERATED EVENTS
*******************************************************************************/

void v_Common_enable_uwb();
void v_Common_disable_uwb();

/*******************************************************************************
    GLOBAL CONSTANTS
*******************************************************************************/
#ifdef __cplusplus
}
#endif

#endif /* IMU_LSMDSOX_H */