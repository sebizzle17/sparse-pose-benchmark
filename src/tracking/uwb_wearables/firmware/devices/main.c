/*******************************************************************************
    INCLUDES
*******************************************************************************/

#include <stdint.h>
#include <string.h>
#include "nordic_common.h"
#include "nrf.h"
#include "nrf_sdh.h"
#include "nrf_sdh_soc.h"
#include "nrf_sdh_ble.h"
#include "app_timer.h"
#include "app_util_platform.h"

#include "nrf_log.h"
#include "nrf_log_ctrl.h"
#include "nrf_log_default_backends.h"

#include "nrf_drv_usbd.h"
#include "nrf_drv_clock.h"
#include "nrf_gpio.h"
#include "nrf_delay.h"

#include "app_error.h"
#include "app_util.h"
#include "app_timer.h"
#include "nrf_drv_clock.h"
#include "nrf_drv_timer.h"

#include "custom_board.h"
#include "modules/Common/common.h"
#include "modules/Battery/battery.h"
#include "modules/USB_driver/usb.h"
#include "modules/BLE_driver/ble.h"
#include "modules/SPI_driver/spi.h"
#include "modules/IMU_driver/imu.h"
#include "modules/UWB_driver/uwb.h"
#include "main.h"

/*******************************************************************************
    MACRO DEFINITIONS
*******************************************************************************/

#define N_DATA_BATCHING                  4 // how many IMU messages do we batch at a time (max 4)

#define SEND_DATA_TIMER_INTERVAL         APP_TIMER_TICKS(5)
#define MAG_POLL_TIMER_INTERVAL          APP_TIMER_TICKS(10)
#define DEVICE_STATS_TIMER_INTERVAL      APP_TIMER_TICKS(2000) /* Get battery voltage, UWB voltage and temperature every 2s */

APP_TIMER_DEF(m_send_data_timer);
APP_TIMER_DEF(m_mag_read_timer);
APP_TIMER_DEF(m_dev_stats_timer);

#if BUILD_UWB_SLAVE
APP_TIMER_DEF(m_uwb_slave_watchdog);
#else
APP_TIMER_DEF(m_uwb_tx_timer);
#endif

static uint8_t combined_data[N_DATA_BATCHING * 50];
static data_queue_t data_to_send = {0};

/* device statistics */
typedef struct __attribute__((packed, aligned(1)))
{
    uint32_t u32_timestamp;
    uint8_t u8_board_id;
    uint8_t u8_battery_percentage;
    float f_uwb_temp;
    float f_uwb_volt;
    int8_t i8_rssi;
    uint16_t u16_seq;
} stats_buffer_t; // size of this struct 4 + 1 + 1 + 4 + 4 + 2  = 16 bytes

static stats_buffer_t device_stats;
static uint16_t u16_stat_seq = 0;
static data_queue_t escaped_stats_data_to_send;

/*******************************************************************************
    LOCAL FUNCTION PROTOTYPES
*******************************************************************************/
static void v_Main_data_send_timer_handler(void * p_context);
static void v_Main_read_mag_timer_handler(void * p_context);
static void v_Main_device_stats_timer_handler(void * p_context);
/*******************************************************************************
   TIMER FUNCTIONS
*******************************************************************************/

void v_timers_init(void)
{
    ret_code_t err_code = app_timer_init();
    APP_ERROR_CHECK(err_code);

    err_code = app_timer_create(&m_send_data_timer, APP_TIMER_MODE_REPEATED, v_Main_data_send_timer_handler);
    APP_ERROR_CHECK(err_code);

    err_code = app_timer_create(&m_mag_read_timer, APP_TIMER_MODE_REPEATED, v_Main_read_mag_timer_handler);
    APP_ERROR_CHECK(err_code);

    err_code = app_timer_create(&m_dev_stats_timer, APP_TIMER_MODE_REPEATED, v_Main_device_stats_timer_handler);
    APP_ERROR_CHECK(err_code);

    #if BUILD_UWB_SLAVE
    err_code = app_timer_create(&m_uwb_slave_watchdog, APP_TIMER_MODE_REPEATED, v_Uwb_slave_watchdog_timer_handler);

    #else
    err_code = app_timer_create(&m_uwb_tx_timer, APP_TIMER_MODE_REPEATED, v_Uwb_master_tx_timer_handler);
    APP_ERROR_CHECK(err_code);
    #endif

}

void v_timers_start(void)
{

    ret_code_t err_code = app_timer_start(m_send_data_timer, SEND_DATA_TIMER_INTERVAL, NULL);
    APP_ERROR_CHECK(err_code);

    err_code = app_timer_start(m_mag_read_timer, MAG_POLL_TIMER_INTERVAL, NULL);
    APP_ERROR_CHECK(err_code);

    err_code = app_timer_start(m_dev_stats_timer, DEVICE_STATS_TIMER_INTERVAL, NULL);
    APP_ERROR_CHECK(err_code);

    #if BUILD_UWB_SLAVE
    err_code = app_timer_start(m_uwb_slave_watchdog, UWB_RX_WATCHDOG_TIMER_INTERVAL, NULL);

    #else
    err_code = app_timer_start(m_uwb_tx_timer, UWB_TX_TIMER_INTERVAL, NULL);
    APP_ERROR_CHECK(err_code);
    #endif

    // reset flags
    b_Common_read_mag_flag = false;
    b_Common_uwb_master_tx_flag = false;

}



/*******************************************************************************
   TIMER EVENT HANDLERS
*******************************************************************************/
static void v_Main_read_mag_timer_handler(void * p_context)
{
    UNUSED_PARAMETER(p_context);
    b_Common_read_mag_flag = true;
}


static void v_Main_data_send_timer_handler(void * p_context)
{
    UNUSED_PARAMETER(p_context);
 // Assuming that escaped_imu_data_to_send.u8_data is a byte array and escaped_imu_data_to_send.u8_length is its length
    uint32_t combined_length = 0;

    // Reset the combined_data buffer
    memset(combined_data, 0x00, sizeof(combined_data));

    // Extract up to 'n' elements from the queue and combine them
    for (uint32_t i = 0; i < N_DATA_BATCHING; ++i)
    {
        if(!nrf_queue_is_empty(p_to_data_queue))
        {
            memset(&data_to_send, 0x00, sizeof(data_to_send));
            nrf_queue_pop(p_to_data_queue, &data_to_send);

            memcpy(&combined_data[combined_length], &data_to_send.u8_data[0], data_to_send.u8_length);
            combined_length += data_to_send.u8_length;
        }
        else
        {
            break;  // Exit the loop if the queue is empty
        }
    }

    // Now, send the combined data via BLE or USB
    if (combined_length > 0)
    {
        if (b_Common_ble_connected)
        {
            v_ble_send(combined_data, combined_length);
            nrf_gpio_pin_toggle(LED_R);

        }
        else if(b_Common_usb_connected)
        {
            v_usb_write(combined_data, combined_length);
            nrf_gpio_pin_toggle(LED_R);
        }
    }
}

static void v_Main_device_stats_timer_handler(void * p_context)
{
    UNUSED_PARAMETER(p_context);

    /* prepare message struct */
    device_stats.u32_timestamp = u32_Common_get_last_used_timestamp();// u32_Common_get_current_timerstamp();
    device_stats.u8_board_id = DEVICE_ID;

    /* get battery voltage */
    device_stats.u8_battery_percentage = u8_bat_update(); /* reads ADC */
    
    /* get uwb module temperature */
    v_Uwb_update_stats(); /*  retrieve the latest UWB temperature and voltage*/
    device_stats.f_uwb_temp = f_Uwb_get_temp(); 
    device_stats.f_uwb_volt = f_Uwb_get_volt();
    
    /* get ble rssi if available */
    if (b_Common_ble_connected)
    {
        device_stats.i8_rssi = i8_ble_get_rssi();
    } else {
        device_stats.i8_rssi = 0;
    }
    /* package and add to queue */
    u16_stat_seq++;
    device_stats.u16_seq = u16_stat_seq;

    /* encode data for sending */
    escaped_stats_data_to_send.u8_length = u8_Common_HDLCFrame((uint8_t *)&device_stats, (uint8_t)sizeof(device_stats), &escaped_stats_data_to_send.u8_data[0]);

    /* queue data */
    if (e_Common_device_state == DEVICE_STREAMING)
    {
        if (nrf_queue_is_full(p_to_data_queue))
        {
            // if the queue is full, discard the oldest item
            nrf_queue_pop(p_to_data_queue, NULL);
        }
        nrfx_err_t err_code = nrf_queue_push(p_to_data_queue, &escaped_stats_data_to_send);
        APP_ERROR_CHECK(err_code);
    }

    /* reset the holding buffer */
    memset(&escaped_stats_data_to_send, 0x00, sizeof(escaped_stats_data_to_send));
}

/*******************************************************************************
   TIMER EVENT HANDLERS
*******************************************************************************/

/** @brief Function for initializing the nrf_log module. */
static void log_init(void)
{
    ret_code_t err_code = NRF_LOG_INIT(NULL);
    APP_ERROR_CHECK(err_code);

    NRF_LOG_DEFAULT_BACKENDS_INIT();
}

/** @brief Application main function. */
int main(void)
{
    ret_code_t ret;

    // reset flags
    e_Common_device_state = DEVICE_STANDBY;
    b_Common_read_mag_flag = false;
    b_Common_ble_connected = false;
    b_Common_usb_connected = false;
    b_Common_blink_led_flag = false;
    b_Common_uwb_enabled = false;

    #if BUILD_UWB_SLAVE
    #else
    b_Common_uwb_master_tx_flag = false;
    #endif

    // Initialize.
    log_init();

    ret = nrf_drv_clock_init();
    APP_ERROR_CHECK(ret);
    v_timers_init();

    v_Common_gpio_init();
    v_Common_gpiote_init();
    v_Common_watchdog_init();
    v_bat_init();

    v_usb_init();

    v_spi_init();
    v_Imu_init();
    v_Uwb_init(); // enables UWB by default


    v_ble_init();

    v_timers_start();
    // v_disable_ble();

    // Enter main loop.
    while(1)
    {
        v_Common_feed_watchdog();
        v_Common_processCommand();
        v_Imu_ProcessImu();
        
        while (b_process_usb_queue())
        {
                /* Nothing to do */
        }
    }
}
