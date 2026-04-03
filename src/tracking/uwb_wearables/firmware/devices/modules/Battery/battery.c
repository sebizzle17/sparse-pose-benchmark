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

#include "main.h"
#include "nrf_drv_saadc.h"
#include "custom_board.h"
#include "common.h"


/*******************************************************************************
    LOCAL MACRO DEFINITIONS
*******************************************************************************/


#define LINEAR_INTERPOLATION_VAL_MAX_MIN(VAL, MAX, MIN)  \
    ((uint8_t)(((VAL) - (MIN)) * 100 / ((MAX) - (MIN))))

/*******************************************************************************
    LOCAL TYPE DEFINITIONS
*******************************************************************************/

/*******************************************************************************
    LOCAL FUNCTION PROTOTYPES
*******************************************************************************/
static void saadc_callback(nrf_drv_saadc_evt_t const * p_event);
static uint8_t calculate_battery_percentage(uint32_t voltage_mv);
static uint16_t adc_to_millivolts(nrf_saadc_value_t adc_value);
static uint8_t linear_interpolation_percentage(uint16_t x0, uint16_t y0, uint16_t x1, uint16_t y1, uint16_t x);

/*******************************************************************************
    LOCAL VARIABLE DECLARATIONS
*******************************************************************************/
static nrf_saadc_value_t adc_result; 

/*******************************************************************************
    EXPORTED FUNCTIONS
*******************************************************************************/
void v_bat_init(void)
{
    ret_code_t err_code;

    /* initialize ADC */
    nrf_drv_saadc_config_t saadc_config = NRF_DRV_SAADC_DEFAULT_CONFIG; // default resolution is 12 bits
    saadc_config.resolution = NRF_SAADC_RESOLUTION_12BIT;
    err_code = nrf_drv_saadc_init(&saadc_config, saadc_callback);
    APP_ERROR_CHECK(err_code);

    /* configure ADC channel */
    nrf_saadc_channel_config_t channel_config = NRF_DRV_SAADC_DEFAULT_CHANNEL_CONFIG_SE(NRF_SAADC_INPUT_AIN4);

    err_code = nrf_drv_saadc_channel_init(0, &channel_config);
    APP_ERROR_CHECK(err_code);

}

/*******************************************************************************
    INTERRUPT SERVICE ROUTINES
*******************************************************************************/

uint8_t u8_bat_update(void)
{
    /* read ADC  */
    nrf_drv_saadc_sample_convert(0, &adc_result);
    /* convert adc value to voltage */
    uint32_t voltage_mv = adc_to_millivolts(adc_result);
    /* convert voltage to percentage */ 
    return calculate_battery_percentage(voltage_mv);
}

/*******************************************************************************
    STATIC FUNCTIONS
*******************************************************************************/
static uint16_t adc_to_millivolts(nrf_saadc_value_t adc_value)
{
    /* V = RESULT * REFERENCE / GAIN / (2 ^ (RESOLUTION)) / DIVIDER SCALING in volts*/
    return ( 2 * ((adc_value * 3600) / 4096));
}


static void saadc_callback(nrf_drv_saadc_evt_t const * p_event)
{
    UNUSED_PARAMETER(p_event);
}
static uint8_t linear_interpolation_percentage(uint16_t x0, uint16_t y0, uint16_t x1, uint16_t y1, uint16_t x)
{

    float y = y0 + ((float)(x - x0) / (x1 - x0)) * (y1 - y0);
    return (uint8_t)y;
}

static uint8_t calculate_battery_percentage(uint32_t voltage_mv)
{
    uint8_t percentage = 0;
    if (voltage_mv >= 4200)
    {
        percentage = 100;
    }
    else if (voltage_mv >= 3800) // Between 100% and 90%
    {
        percentage =  linear_interpolation_percentage(3800, 90, 4200, 100, voltage_mv);
    }
    else if (voltage_mv >= 3400) // Between 90% and 20%
    {
        percentage =  linear_interpolation_percentage(3400, 20, 3800, 90, voltage_mv);
    }
    else if (voltage_mv >= 3000) // Between 20% and 0%
    {
        percentage =  linear_interpolation_percentage(3000, 0, 3400, 20, voltage_mv);
    }
    else
    {
        percentage =  0;
    }
    return percentage;    
}