/*******************************************************************************
    INCLUDES
*******************************************************************************/
#include <string.h>

#include "nrf_gpio.h"
#include "nrf_drv_wdt.h"
#include "nrf_drv_gpiote.h"
#include "app_timer.h"
#include "nrf_drv_clock.h"
#include "nrf_drv_timer.h"

// #include "../IMU_driver/imu.h"
#include "custom_board.h"
#include "common.h"

/*******************************************************************************
    LOCAL MACRO DEFINITIONS
*******************************************************************************/

/* Usually HDLC framing uses 0x7E as frame boudary and 0x7D as escape octet,
that becomes 0X5E after inversion mask is applied. To make parsing easier though
we want to use the new line character as framing character. */
#define u8_FRAME_BOUNDARY        (0x0A)
#define u8_ESCAPE_BYTE           (0x7D)
#define u8_INVERSION_MASK        (1<<5)

uint32_t APP_TIMER_TICKS_TO_MS(uint32_t TICKS)
{
    return (uint32_t) ROUNDED_DIV(
        TICKS * 1000 * (APP_TIMER_CONFIG_RTC_FREQUENCY + 1),
        (uint64_t) APP_TIMER_CLOCK_FREQ
    );
}

NRF_QUEUE_DEF(data_queue_t, m_data_queue, DATA_QUEUE_SIZE, NRF_QUEUE_MODE_OVERFLOW);

const nrf_queue_t* p_to_data_queue  = &m_data_queue;

/*******************************************************************************
    LOCAL TYPE DEFINITIONS
*******************************************************************************/

/*******************************************************************************
    LOCAL FUNCTION PROTOTYPES
*******************************************************************************/
static void v_Common_watchdog_event_handler(void);

/*******************************************************************************
    LOCAL VARIABLE DECLARATIONS
*******************************************************************************/
nrf_drv_wdt_channel_id m_channel_id; /* watchdog timer */

volatile bool b_commandAvailable = false;
static uint8_t u8_newCommand;

static uint32_t _last_timestamp_ms = 0;
static uint32_t _last_timer_count = 0;

/*******************************************************************************
    EXPORTED FUNCTIONS
*******************************************************************************/

// void v_Common_lfclk_request(void)
// {
//     ret_code_t err_code = nrf_drv_clock_init();
//     APP_ERROR_CHECK(err_code);
//     nrf_drv_clock_lfclk_request(NULL);
// }

/**@brief Function for initializing the Top side LEDs
 * TODO: LEDs also refernce by BSP Library
 */
void v_Common_gpio_init(void)
{
    /*Configure LEDs as output*/
    nrf_gpio_cfg_output (LED_R);
    nrf_gpio_cfg_output (LED_G);
    nrf_gpio_cfg_output (LED_B);
}

/**
 * @brief initialize gpiote driver so that other modules can use GPIO interrupts
 * namely, the imu and uwb modules.
 */
void v_Common_gpiote_init(void)
{
    uint32_t err_code;

    err_code = nrf_drv_gpiote_init();
    APP_ERROR_CHECK(err_code);
}

void v_Common_watchdog_init()
{
    uint32_t err_code;

    nrf_drv_wdt_config_t config = NRF_DRV_WDT_DEAFULT_CONFIG;
    config.reload_value = 10000; // defualt is 2000 -> 1s

    err_code = nrf_drv_wdt_init(&config, v_Common_watchdog_event_handler);
    APP_ERROR_CHECK(err_code);

    err_code = nrf_drv_wdt_channel_alloc(&m_channel_id);
    APP_ERROR_CHECK(err_code);

    nrf_drv_wdt_enable();
}


/**
 * @brief funtion called by modules to feed the watchdog
 *
 */
void v_Common_feed_watchdog()
{
    nrf_drv_wdt_channel_feed(m_channel_id);
}

/**
 * @brief
 *
 * @param p8_data_to_frame : pointer to buffer to frame
 * @param u8_length  length of buffer to frame
 * @param p8_framed_data: pointer to buffer where the framed data is stored.
 * @return uint8_t length of framed buffer
 */
uint8_t u8_Common_HDLCFrame(uint8_t * pu8_data_to_frame, uint8_t u8_length, uint8_t * pu8_framed_data)
{
    uint8_t u8_BytesCount = 0;

    for (uint8_t u8_i=0; u8_i < u8_length; u8_i++)
    {
        if ((pu8_data_to_frame[u8_i] == u8_ESCAPE_BYTE) || (pu8_data_to_frame[u8_i] == u8_FRAME_BOUNDARY))
        {
            pu8_framed_data[u8_BytesCount] = u8_ESCAPE_BYTE;
            u8_BytesCount++;
            pu8_framed_data[u8_BytesCount] = pu8_data_to_frame[u8_i] ^ u8_INVERSION_MASK;
        } else {
            pu8_framed_data[u8_BytesCount] = pu8_data_to_frame[u8_i];
        }
        u8_BytesCount++;
    }

    // add '\n' frame at the end:
    pu8_framed_data[u8_BytesCount] = u8_FRAME_BOUNDARY;
    u8_BytesCount++;

    // printf("L : %d, BC: %d\n", u8_length, u8_BytesCount);

    return u8_BytesCount;
}


uint32_t u32_Common_get_current_timerstamp(){

    uint32_t now = app_timer_cnt_get();
    uint32_t diff = app_timer_cnt_diff_compute(now , _last_timer_count);

    uint32_t new_timestamp = _last_timestamp_ms + APP_TIMER_TICKS_TO_MS(diff);

    _last_timestamp_ms = new_timestamp;
    _last_timer_count = now;

    return new_timestamp;
}

uint32_t u32_Common_get_last_used_timestamp(){

    return _last_timestamp_ms;
}



/**
 * @brief process a command byte received from host
*/
void v_Common_processCommand()
{
    if (b_commandAvailable)
    {
        b_commandAvailable = false;
        nrf_gpio_pin_toggle(LED_G);
        switch (u8_newCommand)
        {
            case 0x63: //"c - for calibrate "
                e_Common_device_state = DEVICE_CALIBRATION;
                break;

            case 0x73: //"s - for start streaming "
                e_Common_device_state = DEVICE_STREAMING;

                // reset timestamp
                _last_timer_count = app_timer_cnt_get(); // now
                _last_timestamp_ms = 0;
                break;

            case 0x71: //"q - for quit"
                e_Common_device_state = DEVICE_STANDBY;
                break;

            case 0x64: //"d = for disable uwb"
                v_Common_disable_uwb();
                break;

            case 0x65: //"e - for enable uwb"
                v_Common_enable_uwb();
                break;

            default:
                break;
        }
    }
}

/*******************************************************************************
    INTERRUPT SERVICE ROUTINES
*******************************************************************************/

static void v_Common_watchdog_event_handler()
{
    // printf("watchdog event triggered\n");
}


void v_Common_ReceiveByte(uint8_t u8_CommandByte)
{
    b_commandAvailable = true;
    u8_newCommand = u8_CommandByte;
}

/*******************************************************************************
    STATIC FUNCTIONS
*******************************************************************************/