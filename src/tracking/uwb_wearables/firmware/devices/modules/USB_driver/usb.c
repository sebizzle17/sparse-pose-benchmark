/*******************************************************************************
    INCLUDES
*******************************************************************************/
#include "nrf_drv_usbd.h"
#include "app_usbd_core.h"
#include "app_usbd.h"
#include "app_usbd_string_desc.h"
#include "app_usbd_cdc_acm.h"
#include "bsp_btn_ble.h"
#include "boards.h"
#include "nrf_log.h"
#include "nrf_log_ctrl.h"
#include "nrf_log_default_backends.h"

#include "../Common/common.h"
/*******************************************************************************
    LOCAL MACRO DEFINITIONS
*******************************************************************************/
#define LED_CDC_ACM_CONN        (BSP_BOARD_LED_2)
#define LED_CDC_ACM_RX          (BSP_BOARD_LED_3)

#define CDC_ACM_COMM_INTERFACE  0
#define CDC_ACM_COMM_EPIN       NRF_DRV_USBD_EPIN2

#define CDC_ACM_DATA_INTERFACE  1
#define CDC_ACM_DATA_EPIN       NRF_DRV_USBD_EPIN1
#define CDC_ACM_DATA_EPOUT      NRF_DRV_USBD_EPOUT1

#define MAX_USB_DATA_LEN        (NRF_SDH_BLE_GATT_MAX_MTU_SIZE - 3)
#define ENDLINE_STRING "\r\n"

/*******************************************************************************
    LOCAL TYPE DEFINITIONS
*******************************************************************************/


/*******************************************************************************
    LOCAL FUNCTION PROTOTYPES
*******************************************************************************/
static void cdc_acm_user_ev_handler(app_usbd_class_inst_t const * p_inst,
                                    app_usbd_cdc_acm_user_event_t event);
static void usbd_user_ev_handler(app_usbd_event_type_t event);

/** @brief CDC_ACM class instance */
APP_USBD_CDC_ACM_GLOBAL_DEF(m_app_cdc_acm,
                            cdc_acm_user_ev_handler,
                            CDC_ACM_COMM_INTERFACE,
                            CDC_ACM_DATA_INTERFACE,
                            CDC_ACM_COMM_EPIN,
                            CDC_ACM_DATA_EPIN,
                            CDC_ACM_DATA_EPOUT,
                            APP_USBD_CDC_COMM_PROTOCOL_AT_V250);

/*******************************************************************************
    LOCAL VARIABLE DECLARATIONS
*******************************************************************************/
static bool b_usb_connected = false;
static bool b_usb_port_open = false;

static char m_cdc_data_array[MAX_USB_DATA_LEN];

static const app_usbd_config_t usbd_config = {
    .ev_state_proc = usbd_user_ev_handler
};

/*******************************************************************************
    EXPORTED FUNCTIONS
*******************************************************************************/
void v_usb_init(void){
    ret_code_t ret;

    ret = app_usbd_init(&usbd_config);
    APP_ERROR_CHECK(ret);

    app_usbd_class_inst_t const * class_cdc_acm = app_usbd_cdc_acm_class_inst_get(&m_app_cdc_acm);
    ret = app_usbd_class_append(class_cdc_acm);
    APP_ERROR_CHECK(ret);

    ret = app_usbd_power_events_enable();
    APP_ERROR_CHECK(ret);

}

void v_usb_write(uint8_t* data, uint8_t length)
{
    ret_code_t ret = 0;
    ret = app_usbd_cdc_acm_write(&m_app_cdc_acm,data,length);
    if ((ret != NRF_ERROR_INVALID_STATE) && (ret != NRF_ERROR_BUSY))
    {
        APP_ERROR_CHECK(ret);
    }
}

bool b_process_usb_queue()
{
    // Turn off USB so that there aren't too many serial ports open when testing.
    // Comment out whe using battery power because it's not useful then
    // if (b_Common_ble_connected && b_usb_connected)
    // {
    //     app_usbd_stop();
    //     b_usb_connected = false;
    // }
    return app_usbd_event_queue_process();
}

/*******************************************************************************
    INTERRUPT SERVICE ROUTINES
*******************************************************************************/

/** @brief User event handler @ref app_usbd_cdc_acm_user_ev_handler_t */
static void cdc_acm_user_ev_handler(app_usbd_class_inst_t const * p_inst,
                                    app_usbd_cdc_acm_user_event_t event)
{
    app_usbd_cdc_acm_t const * p_cdc_acm = app_usbd_cdc_acm_class_get(p_inst);

    switch (event)
    {
        case APP_USBD_CDC_ACM_USER_EVT_PORT_OPEN:
        {
            /*Set up the first transfer*/
            ret_code_t ret = app_usbd_cdc_acm_read(&m_app_cdc_acm,
                                                   m_cdc_data_array,
                                                   1);
            UNUSED_VARIABLE(ret);
            bsp_board_led_on(LED_CDC_ACM_CONN);
            b_usb_port_open = true;
            b_Common_usb_connected = true;
            NRF_LOG_INFO("CDC ACM port opened");
            break;
        }

        case APP_USBD_CDC_ACM_USER_EVT_PORT_CLOSE:
            NRF_LOG_INFO("CDC ACM port closed");
            b_usb_port_open = false;
            b_Common_usb_connected = false;
            bsp_board_led_off(LED_CDC_ACM_CONN);
            break;

        case APP_USBD_CDC_ACM_USER_EVT_TX_DONE:
            break;

        case APP_USBD_CDC_ACM_USER_EVT_RX_DONE:
        {
            ret_code_t ret;
            static uint8_t index = 0;
            index++;

            do
            {
                if ((m_cdc_data_array[index - 1] == '\n') ||
                    (m_cdc_data_array[index - 1] == '\r') ||
                    (index >= (MAX_USB_DATA_LEN)))
                {
                    if (index > 1)
                    {
                        bsp_board_led_invert(LED_CDC_ACM_RX);
                        NRF_LOG_DEBUG("Ready to send data over BLE NUS");
                        NRF_LOG_HEXDUMP_DEBUG(m_cdc_data_array, index);

                        do
                        {
                            // uint16_t length = (uint16_t)index;
                            // if (length + sizeof(ENDLINE_STRING) < MAX_USB_DATA_LEN)
                            // {
                            //     memcpy(m_cdc_data_array + length, ENDLINE_STRING, sizeof(ENDLINE_STRING));
                            //     length += sizeof(ENDLINE_STRING);
                            // }

                            v_Common_ReceiveByte(m_cdc_data_array[0]);

                            /* only relay over usb if we aren't streaming */
                            if( e_Common_device_state == DEVICE_STANDBY)
                            {
                                v_usb_write((uint8_t *)m_cdc_data_array, index);
                            }

                            // // ret = ble_nus_data_send(&m_nus,
                            // //                         (uint8_t *) m_cdc_data_array,
                            // //                         &length,
                            // //                         m_conn_handle);

                            // if (ret == NRF_ERROR_NOT_FOUND)
                            // {
                            //     NRF_LOG_INFO("BLE NUS unavailable, data received: %s", m_cdc_data_array);
                            //     break;
                            // }

                            // if (ret == NRF_ERROR_RESOURCES)
                            // {
                            //     NRF_LOG_ERROR("BLE NUS Too many notifications queued.");
                            //     break;
                            // }

                            if ((ret != NRF_ERROR_INVALID_STATE) && (ret != NRF_ERROR_BUSY))
                            {
                                APP_ERROR_CHECK(ret);
                            }
                        }
                        while (ret == NRF_ERROR_BUSY);
                    }

                    index = 0;
                }

                // /*Get amount of data transferred*/
                // size_t size = app_usbd_cdc_acm_rx_size(p_cdc_acm);
                // NRF_LOG_DEBUG("RX: size: %lu char: %c", size, m_cdc_data_array[index - 1]);

                /* Fetch data until internal buffer is empty */
                ret = app_usbd_cdc_acm_read(&m_app_cdc_acm,
                                            &m_cdc_data_array[index],
                                            1);

                if (ret == NRF_SUCCESS)
                {
                    index++;
                }
            }
            while (ret == NRF_SUCCESS);

            break;
        }
        default:
            break;
    }
}

static void usbd_user_ev_handler(app_usbd_event_type_t event)
{
    switch (event)
    {
        case APP_USBD_EVT_DRV_SUSPEND:
            break;

        case APP_USBD_EVT_DRV_RESUME:
            break;

        case APP_USBD_EVT_STARTED:
            break;

        case APP_USBD_EVT_STOPPED:
            app_usbd_disable();
            break;

        case APP_USBD_EVT_POWER_DETECTED:
            NRF_LOG_INFO("USB power detected");

            if (!nrf_drv_usbd_is_enabled())
            {
                app_usbd_enable();
            }
            break;

        case APP_USBD_EVT_POWER_REMOVED:
        {
            NRF_LOG_INFO("USB power removed");
            bsp_board_led_off(LED_CDC_ACM_CONN);
            b_usb_connected = false;
            app_usbd_stop();
        }
            break;

        case APP_USBD_EVT_POWER_READY:
        {
            NRF_LOG_INFO("USB ready");
            b_usb_connected = true;
            app_usbd_start();
        }
            break;

        default:
            break;
    }
}

/*******************************************************************************
    STATIC FUNCTIONS
*******************************************************************************/
