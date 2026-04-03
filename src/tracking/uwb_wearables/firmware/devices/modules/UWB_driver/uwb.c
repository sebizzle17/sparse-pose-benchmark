/*******************************************************************************
    INCLUDES
*******************************************************************************/
#include <string.h>
#include "nrf_delay.h"
#include "app_timer.h"
#include "nrf_queue.h"
#include "nrf_log.h"
#include "nrf_log_ctrl.h"
#include "nrf_log_default_backends.h"
#include "nrf_drv_gpiote.h"

#include "app_timer.h"
#include "nrf_drv_clock.h"
#include "nrf_drv_timer.h"

#include "../Common/common.h"
#include "custom_board.h"
#include "../BLE_driver/ble.h"
#include "../USB_driver/usb.h"
#include "../SPI_driver/spi.h"

#include "main.h"
#include "DWM3000/deca_device_api.h"
#include "DWM3000/deca_regs.h"
#include "uwb.h"

/*******************************************************************************
    LOCAL MACRO DEFINITIONS
*******************************************************************************/
#define SPEED_OF_LIGHT (299702547)

/* UWB microsecond (uus) to device time unit (dtu, around 15.65 ps) conversion factor.
 * 1 uus = 512 / 499.2 µs and 1 µs = 499.2 * 128 dtu. */
#define UUS_TO_DWT_TIME 63898

/*******************************************************************************
    LOCAL TYPE DEFINITIONS
*******************************************************************************/
typedef enum
{
    MASTER_REQUEST_1 = 1,
    SLAVE_REPLY,
    MASTER_REQUEST_2,
    SLAVE_REPORT,
} FrameType_t;

// TODO think about pack / align
typedef struct __attribute__((packed))
{
    uint8_t address;
    uint8_t type;
    uint16_t message_count;
} RangingFrame_t;

typedef struct __attribute__((packed))
{
    uint8_t address;
    uint8_t type;
    uint16_t message_count;
    uint32_t timediff_master;
    uint32_t timediff_with_slaves[MAX_NUM_OF_UWB_SLAVES]; // careful with maximum message length
} ReportRangingFrame_t;

typedef struct __attribute__((packed, aligned(1)))
{
    uint32_t u32_timestamp;
    uint8_t u8_board_id;
    uint8_t u8_remote_id;
    float distance; // 32 bits
    uint16_t u16_seq;
} uwb_buffer_t; // size of this struct 4 + 2 + 4 + 2  = 12 bytes

typedef union 
{
    uint16_t u16_stats;
    uint8_t u8_stats[2];
} uwb_stats_t;

#if BUILD_UWB_SLAVE
typedef enum
{
    IDLE,
    MASTER_REQUEST_1_RECEIVED,
    SLAVE_REPORT_SENT,
    SLAVE_REPORT_RECEIVED
} e_Uwb_State_t;

typedef struct
{
    uint32_t timestamp_master_request_1;
    uint32_t timestamp_slave_report_sent;
    uint32_t timestamp_slave_report_recv[MAX_NUM_OF_UWB_SLAVES];

    uint32_t timediff_other_slaves[MAX_NUM_OF_UWB_SLAVES];

} RawRanginResult_t;

#else

typedef enum
{
    IDLE,
    MASTER_REQUEST_1_SENT,
    SLAVE_REPORT_RECEIVED
} e_Uwb_State_t;

typedef struct
{
    /* logged on master*/
    uint32_t timestamp_master_request_1_sent;
    uint32_t timestamp_slave_report_recv[MAX_NUM_OF_UWB_SLAVES];
    /* logged on slave */
    int32_t timediff[MAX_NUM_OF_UWB_SLAVES];

} RawRanginResult_t;
#endif

/*******************************************************************************
    LOCAL VARIABLE DECLARATIONS
*******************************************************************************/
static uint8_t _address;
volatile e_Uwb_State_t _ranging_state = IDLE;

static ReportRangingFrame_t rrf_Uwb_receivedFrame;
static ReportRangingFrame_t rrf_Uwb_reportFrame;

volatile bool _sending_attempt = false;

static uint16_t u16_slave_acks = 0;
static uint8_t u8_slave_to_process = 0;
static uwb_buffer_t uwb_data;

static data_queue_t escaped_uwb_data_to_send = {0};

static uint16_t u16_sequence_numbers[MAX_NUM_OF_UWB_SLAVES];
static RawRanginResult_t _rawRangingResult;

static double tof = 0;
static double distance = 0.0;

static uint64_t test_eui= 0xFAEDCD01FAEDCD05;
static uint64_t eui= 0;
static uwb_stats_t uwb_stats;

#if BUILD_UWB_SLAVE
static volatile bool _rx_watchdog_set = false;
static bool _slave_report_sent = false;
static uint64_t _time_to_send_slave_reply;
#else
static RangingFrame_t rf_Uwb_masterRequestFrame;
static uint16_t u16_master_tx_count = 0;
#endif

static dwt_config_t config = {
    5,               /* Channel number. */
    DWT_PLEN_64,    /* Preamble length. Used in TX only. */
    DWT_PAC8,        /* Preamble acquisition chunk size. Used in RX only. */
    9,               /* TX preamble code. Used in TX only. */
    9,               /* RX preamble code. Used in RX only. */
    1,               /* 0 to use standard 8 symbol SFD,
                      *   1 to use non-standard 8 symbol,
                      *   2 for non-standard 16 symbol SFD and
                      *   3 for 4z 8 symbol SDF type */
    DWT_BR_6M8,      /* Data rate. */
    DWT_PHRMODE_STD, /* PHY header mode. */
    DWT_PHRRATE_STD, /* PHY header rate. */
    (65 + 8 - 8),   /* SFD timeout (preamble length + 1 + SFD length - PAC size). Used in RX only. */
    DWT_STS_MODE_OFF, /* STS disabled */
    DWT_STS_LEN_64,  /* STS length see allowed values in Enum dwt_sts_lengths_e */
    DWT_PDOA_M0      /* PDOA mode off */
};
/*******************************************************************************
    LOCAL FUNCTION PROTOTYPES
*******************************************************************************/

// UWB event callbacks 
static void v_uwb_gpio_interrupt(nrf_drv_gpiote_pin_t pin, nrf_gpiote_polarity_t action);

static void rx_ok_cb(const dwt_cb_data_t *cb_data);
static void rx_timeout_cb(const dwt_cb_data_t *cb_data);
static void rx_error_cb(const dwt_cb_data_t *cb_data);
static void tx_ok_cb(const dwt_cb_data_t *cb_data);

// initialization 
static int8_t i8_Uwb_SpiTest();

//distance calculation
static uint64_t get_rx_timestamp_u64(void);

// ranging 
#if BUILD_UWB_SLAVE
// static void v_Uwb_slave_tx_timer_handler(void * p_context);
static void v_send_report();
#else
static void v_Uwb_sendInitiatorPoll();
#endif

/*******************************************************************************
    EXPORTED FUNCTIONS
*******************************************************************************/
/** @brief
 * Initialises UWB mdule
*/
void v_Uwb_init(void)
{
    // configure GPIO 
    nrf_gpio_cfg_output(UWB_RST_PIN);
    nrf_gpio_pin_set(UWB_RST_PIN);

    // enable interrupt on rising edge on the microcontroller side
    nrfx_err_t err_code;

    // test spi
    err_code = i8_Uwb_SpiTest();
    APP_ERROR_CHECK(err_code);

    // set spi fast rate
    v_spi_uwb_set_fast();

    //reset
    dwt_softreset();

    // initialize DWM3000 
    err_code = dwt_initialise(DWT_DW_INIT);
    APP_ERROR_CHECK(err_code);

    //configure DWM3000
    err_code  = dwt_configure(&config);

    // /* Configure the TX spectrum parameters (power, PG delay and PG count) */
    // dwt_configuretxrf(&txconfig_options);

    /* Apply default antenna delay values */
    dwt_setrxantennadelay(RX_ANT_DLY);
    dwt_settxantennadelay(TX_ANT_DLY);

    // /* Register the call-backs (SPI CRC error callback is not used). */
    dwt_setcallbacks(&tx_ok_cb, &rx_ok_cb, &rx_timeout_cb, &rx_error_cb, NULL, NULL);

    /* Enable wanted interrupts (TX done, RX good frames, RX timeouts and RX errors). */
    dwt_setinterrupt(SYS_ENABLE_LO_TXFRS_ENABLE_BIT_MASK | // transmit frame sent 
                     SYS_ENABLE_LO_RXFCG_ENABLE_BIT_MASK | // 
                     SYS_ENABLE_LO_RXFTO_ENABLE_BIT_MASK |
                     SYS_ENABLE_LO_RXPTO_ENABLE_BIT_MASK |
                     SYS_ENABLE_LO_RXPHE_ENABLE_BIT_MASK |
                     SYS_ENABLE_LO_RXFCE_ENABLE_BIT_MASK |
                     SYS_ENABLE_LO_RXFSL_ENABLE_BIT_MASK |
                     SYS_ENABLE_LO_RXSTO_ENABLE_BIT_MASK,
                     0,
                     DWT_ENABLE_INT);

    /* Clearing the SPI ready interrupt */
    dwt_write32bitreg(SYS_STATUS_ID, SYS_STATUS_RCINIT_BIT_MASK | SYS_STATUS_SPIRDY_BIT_MASK);

    /* set interrupt pin */
    nrf_drv_gpiote_in_config_t in_config = GPIOTE_CONFIG_IN_SENSE_LOTOHI(true);
    in_config.pull = NRF_GPIO_PIN_NOPULL;

    err_code = nrf_drv_gpiote_in_init(UWB_INT_PIN, &in_config, v_uwb_gpio_interrupt);
    APP_ERROR_CHECK(err_code);

    /* enable interrupt pin  */
    nrf_drv_gpiote_in_event_enable(UWB_INT_PIN, true);

    /* Set delay to turn reception on after transmission of the frame.*/
    // dwt_setrxaftertxdelay(TX_TO_RX_DELAY_US);

    /* set rx timeout to reset the module if it freezes */
    // dwt_setrxtimeout(RESPONSE_RX_TIMEOUT_US);

    /* set state */
    _ranging_state = IDLE;

    u16_slave_acks = 0;
    uwb_data.u8_board_id = DEVICE_ID;
    uwb_data.u16_seq = 0;

    /* enable UWB by default*/
    v_Common_enable_uwb();
}

void v_Uwb_update_stats(void)
{
    uwb_stats.u16_stats =  dwt_readtempvbat();
}
float f_Uwb_get_temp(void)
{
    return dwt_convertrawtemperature(uwb_stats.u8_stats[1]);
}
float f_Uwb_get_volt(void)
{
    return dwt_convertrawvoltage(uwb_stats.u8_stats[0]);
}

void v_Common_enable_uwb()
{
    if (!b_Common_uwb_enabled)
    {
        b_Common_uwb_enabled = true;
        #if BUILD_UWB_SLAVE
            /* start receiver */
            dwt_rxenable(DWT_START_RX_IMMEDIATE);
            _rx_watchdog_set = false;
        #else
        /* initiator : the initiator poll message is always the same */
        rf_Uwb_masterRequestFrame.address = DEVICE_ID;
        rf_Uwb_masterRequestFrame.type = MASTER_REQUEST_1;
        rf_Uwb_masterRequestFrame.message_count = u16_master_tx_count;

        // /* initiator: periodically send master request messages */
        #endif
    }
}

void v_Common_disable_uwb()
{
    b_Common_uwb_enabled = false;
    dwt_forcetrxoff();
}

/*******************************************************************************
    INTERRTUPT SERVICE ROUTINES
*******************************************************************************/
static void v_uwb_gpio_interrupt(nrf_drv_gpiote_pin_t pin, nrf_gpiote_polarity_t action)
{
    dwt_isr();
}

static void rx_ok_cb(const dwt_cb_data_t *cb_data)
{
    nrf_gpio_pin_toggle(LED_R);
    /* Clear local RX buffer to avoid having leftovers from previous receptions.*/
    memset(&rrf_Uwb_receivedFrame, 0x00, sizeof(rrf_Uwb_receivedFrame));

    /* A frame has been received, copy it to our local buffer. */
    if (cb_data->datalength <= sizeof(ReportRangingFrame_t)+FCS_LEN) {
    
        dwt_readrxdata((uint8_t *)(&rrf_Uwb_receivedFrame), cb_data->datalength-FCS_LEN, 0);
    
    } else  {
        dwt_readrxdata((uint8_t *)(&rrf_Uwb_receivedFrame), sizeof(rrf_Uwb_receivedFrame), 0);
    }

    /* get the reception timestamp */
    uint64_t u64_timestamp_recv = get_rx_timestamp_u64();
    uint32_t u32_timestamp_recv = dwt_readrxtimestamplo32();
    uint8_t u8_slave = rrf_Uwb_receivedFrame.address;

    /* decide what to do depending on the type of message we received*/
    switch (rrf_Uwb_receivedFrame.type)
    {
    #if BUILD_UWB_SLAVE
        case MASTER_REQUEST_1:

            /* reset state machine helpers */
            u16_slave_acks = 0;
            _sending_attempt = false;
            _slave_report_sent = false;

            /* clear any timestamps we have saved from the previous exchange */
            memset(&_rawRangingResult, 0x00, sizeof(_rawRangingResult));
            memset(&rrf_Uwb_reportFrame, 0x00, sizeof(rrf_Uwb_reportFrame));

            _rawRangingResult.timestamp_master_request_1 = u32_timestamp_recv;

            /* update the ranging state */
            _ranging_state = MASTER_REQUEST_1_RECEIVED;
            
            dwt_rxenable(DWT_START_RX_IMMEDIATE);
            
            if (DEVICE_ID == 1){
                v_send_report(u64_timestamp_recv);
            }
            
            _rx_watchdog_set = true;

        #if UWB_DEBUG
        printf("\ngot mr1, %ld\n", app_timer_cnt_get());
        #endif

        break;

    case SLAVE_REPORT:
        
        /* populate the timestamp */
        _rawRangingResult.timestamp_slave_report_recv[u8_slave - 1] = u32_timestamp_recv;

        /* copy slave report data we need */
        memcpy(&_rawRangingResult.timediff_other_slaves,
               &rrf_Uwb_receivedFrame.timediff_with_slaves,
               sizeof(_rawRangingResult.timediff_other_slaves));


        /* update ack tracker */
        u16_slave_acks |= (uint8_t)(1 << (u8_slave - 1));

        /* update slave to process */
        u8_slave_to_process = u8_slave;

        /* update ranging state*/
        _ranging_state = SLAVE_REPORT_RECEIVED;

        /* led */
        nrf_gpio_pin_toggle(LED_R);
        _rx_watchdog_set = true;

        if (u8_slave == (DEVICE_ID - 1)) // this means : send when you receive from the device before you 
        {
            v_send_report(u64_timestamp_recv);
        }
        else
        {
            if (_rawRangingResult.timediff_other_slaves[DEVICE_ID - 1] != 0) //
            {
                /* Read carrier integrator value and calculate clock offset ratio */
                float clockOffsetRatio = ((float)dwt_readclockoffset()) / (uint32_t)(1<<26);

                /* compute the tof ss-twr */
                tof = ((_rawRangingResult.timestamp_slave_report_recv[u8_slave_to_process - 1]-_rawRangingResult.timestamp_slave_report_sent // master: receive - sent
                                        - rrf_Uwb_receivedFrame.timediff_with_slaves[DEVICE_ID - 1]* (1 - clockOffsetRatio)) / (float)2.0) * (float)DWT_TIME_UNITS;
                distance = tof * SPEED_OF_LIGHT;

                /* increase sequence counter */
                u16_sequence_numbers[u8_slave_to_process - 1]++;

                /* pack the struct to send */
                uwb_data.u32_timestamp = u32_Common_get_last_used_timestamp(); //u32_Common_get_current_timerstamp(); // timestamp uwb data with the latest imu data
                uwb_data.u8_remote_id = u8_slave_to_process;
                uwb_data.distance = (float) distance;
                uwb_data.u16_seq = rrf_Uwb_receivedFrame.message_count; //u16_sequence_numbers[u8_slave_to_process - 1];

                escaped_uwb_data_to_send.u8_length = u8_Common_HDLCFrame((uint8_t *)&uwb_data, (uint8_t)sizeof(uwb_data), &escaped_uwb_data_to_send.u8_data[0]);

                /* queue data */
                if (e_Common_device_state == DEVICE_STREAMING)
                {
                    if (nrf_queue_is_full(p_to_data_queue))
                    {
                        // if the queue is full, discard the oldest item
                        nrf_queue_pop(p_to_data_queue, NULL);
                    }
                    nrfx_err_t err_code = nrf_queue_push(p_to_data_queue, &escaped_uwb_data_to_send);
                    APP_ERROR_CHECK(err_code);
                }
                /* reset the holding buffer */
                memset(&escaped_uwb_data_to_send, 0x000, sizeof(escaped_uwb_data_to_send));

                u8_slave_to_process = 0;
            }
        }

        /* rewind state */
        if (!_slave_report_sent)
        {
            _ranging_state = MASTER_REQUEST_1_RECEIVED;
        } else {
            _ranging_state = IDLE;
        }
        
        dwt_rxenable(DWT_START_RX_IMMEDIATE);
        
        break;

#else
    case SLAVE_REPORT:

        /* populate the timestamp */
        _rawRangingResult.timestamp_slave_report_recv[u8_slave - 1] = u32_timestamp_recv;
        _rawRangingResult.timediff[u8_slave - 1] = rrf_Uwb_receivedFrame.timediff_master;

        /* update ack tracker */
        u16_slave_acks |= (uint8_t)(1 << (u8_slave - 1));

        /* update slave to process */
        u8_slave_to_process = u8_slave;

        // nrf_gpio_pin_toggle(LED_R);

        /* update ranging state */
        _ranging_state = IDLE;


        /* Read carrier integrator value and calculate clock offset ratio */
        float clockOffsetRatio = ((float)dwt_readclockoffset()) / (uint32_t)(1<<26);

        /* compute the tof ss-twr */
        tof = ((_rawRangingResult.timestamp_slave_report_recv[u8_slave_to_process - 1]-_rawRangingResult.timestamp_master_request_1_sent // master: receive - sent
                                - _rawRangingResult.timediff[u8_slave_to_process - 1]* (1 - clockOffsetRatio)) / (float)2.0) * (float)DWT_TIME_UNITS;
        distance = tof * SPEED_OF_LIGHT;

        /* increase sequence counter */
        u16_sequence_numbers[u8_slave_to_process - 1]++;

        /* pack the struct to send */
        uwb_data.u32_timestamp = u32_Common_get_last_used_timestamp(); //u32_Common_get_current_timerstamp();
        uwb_data.u8_remote_id = u8_slave_to_process;
        uwb_data.distance = (float) distance;
        uwb_data.u16_seq = rrf_Uwb_receivedFrame.message_count; //u16_sequence_numbers[u8_slave_to_process - 1];

        escaped_uwb_data_to_send.u8_length = u8_Common_HDLCFrame((uint8_t *)&uwb_data, (uint8_t)sizeof(uwb_data), &escaped_uwb_data_to_send.u8_data[0]);

        /* queue data */
        if (e_Common_device_state == DEVICE_STREAMING)
        {
            if (nrf_queue_is_full(p_to_data_queue))
            {
                // if the queue is full, discard the oldest item
                nrf_queue_pop(p_to_data_queue, NULL);
            }
            nrfx_err_t err_code = nrf_queue_push(p_to_data_queue, &escaped_uwb_data_to_send);
            APP_ERROR_CHECK(err_code);
        }

        /* reset the holding buffer */
        memset(&escaped_uwb_data_to_send, 0x000, sizeof(escaped_uwb_data_to_send));

        /* if the last slave replied, schedule the next transmission, otherwise, go back to listening */
        if (u8_slave_to_process == MAX_NUM_OF_UWB_SLAVES )
        {
            _ranging_state = IDLE;
            dwt_forcetrxoff();
        } else {
            /* Restart receiving */
            dwt_rxenable(DWT_START_RX_IMMEDIATE);
            _ranging_state = SLAVE_REPORT_RECEIVED;

        }

        #endif

        break;
    
    default:
        /** @todo : do we even get here?*/
        break;
    }


}
static void rx_timeout_cb(const dwt_cb_data_t *cb_data)
{
    #if BUILD_UWB_SLAVE
    dwt_forcetrxoff();
    dwt_rxenable(DWT_START_RX_IMMEDIATE);
    _rx_watchdog_set = false;
    // dwt_setrxtimeout(RESPONSE_RX_TIMEOUT_US);


    #else
    /* turn off receiver so the device can transmit again next */
    dwt_forcetrxoff();
    _sending_attempt = false;
    #endif

}
static void rx_error_cb(const dwt_cb_data_t *cb_data)
{
    #if BUILD_UWB_SLAVE
    dwt_forcetrxoff();
    dwt_rxenable(DWT_START_RX_IMMEDIATE);
    _rx_watchdog_set = false;

    // dwt_setrxtimeout(RESPONSE_RX_TIMEOUT_US);

    #else
    /* turn off receiver so the device can transmit again next */
    dwt_forcetrxoff();
    _sending_attempt = false;
    #endif
}

static void tx_ok_cb(const dwt_cb_data_t *cb_data)
{
    (void) cb_data;
    #if BUILD_UWB_SLAVE
    
    /* record slave report transmitted */
    _rawRangingResult.timestamp_slave_report_sent = dwt_readtxtimestamplo32();
    _rx_watchdog_set = true;

    /* we successfully sent the slave report */
    nrf_gpio_pin_toggle(LED_G);

    
    #else
    /* record master 1 request sending time */
    _rawRangingResult.timestamp_master_request_1_sent = dwt_readtxtimestamplo32();

    /* reset slave replies/reports trackers */
    u16_slave_acks = 0;
    u8_slave_to_process = 0;

    /* update the ranging state */
    _ranging_state = MASTER_REQUEST_1_SENT;

    /* reset sending flag */
    _sending_attempt = false;

    nrf_gpio_pin_toggle(LED_G);
    #endif
}

/*******************************************************************************
    STATIC UTILS FUNCTIONS
*******************************************************************************/

static uint64_t get_rx_timestamp_u64(void)
{
    uint8_t ts_tab[5];
    uint64_t ts = 0;
    int8_t i;
    dwt_readrxtimestamp(ts_tab);
    for (i = 4; i >= 0; i--)
    {
        ts <<= 8;
        ts |= ts_tab[i];
    }
    return ts;
}
#if BUILD_UWB_SLAVE


void v_Uwb_slave_watchdog_timer_handler(void * p_context)
{
    UNUSED_PARAMETER(p_context);
    if( _rx_watchdog_set)
    {
        // everything OK, reset
        _rx_watchdog_set = false;
    } else {
        // device is hanging somewhere, re-enable
        v_Common_disable_uwb();
        v_Common_enable_uwb();
    }

}


static void v_send_report(uint64_t timestamp_of_last_rx)
{
    /* Compute response message transmission time */
    uint32_t resp_tx_time = (timestamp_of_last_rx + (POLL_RX_TO_RESP_TX_DLY_UUS * UUS_TO_DWT_TIME)) >> 8;
    dwt_setdelayedtrxtime(resp_tx_time);

    /* Response TX timestamp is the transmission time we programmed plus the antenna delay. */
    resp_tx_time = (((uint64_t)(resp_tx_time & 0xFFFFFFFEUL)) << 8) + TX_ANT_DLY;

    /* Write all timestamps in the final message*/
    rrf_Uwb_reportFrame.address = DEVICE_ID;
    rrf_Uwb_reportFrame.message_count = rrf_Uwb_receivedFrame.message_count;
    rrf_Uwb_reportFrame.type = SLAVE_REPORT;
    rrf_Uwb_reportFrame.timediff_master = resp_tx_time - _rawRangingResult.timestamp_master_request_1;

     /* compute any time difference with other slaves */
    for (uint8_t u8_i = 0; u8_i < MAX_NUM_OF_UWB_SLAVES; u8_i++)
    {
        /* for all the replies we've received*/
        if (((1 << u8_i) & u16_slave_acks) > 0)
        {
            rrf_Uwb_reportFrame.timediff_with_slaves[u8_i] = resp_tx_time - _rawRangingResult.timestamp_slave_report_recv[u8_i];
        }
        else
        {
            rrf_Uwb_reportFrame.timediff_with_slaves[u8_i] = 0;
        }
    }

    /*send the message*/
    dwt_forcetrxoff(); // turn off receiver before sending.
    dwt_writetxdata(sizeof(rrf_Uwb_reportFrame), (uint8_t *)(&rrf_Uwb_reportFrame),  0);
    dwt_writetxfctrl(sizeof(rrf_Uwb_reportFrame)+FCS_LEN,  0,  0);
    dwt_starttx(DWT_START_TX_DELAYED|DWT_RESPONSE_EXPECTED);
    // dwt_starttx(DWT_START_TX_IMMEDIATE|DWT_RESPONSE_EXPECTED);
}

#else
static void v_Uwb_sendInitiatorPoll()
{
    /* write data to UWB module TX buffer */
    rf_Uwb_masterRequestFrame.message_count ++;
    dwt_forcetrxoff(); // turn off receiver before sending.
    dwt_writetxdata(sizeof(RangingFrame_t),  (uint8_t *)&rf_Uwb_masterRequestFrame, 0); /* Zero offset in TX buffer. */
    dwt_writetxfctrl(sizeof(RangingFrame_t)+FCS_LEN, 0, 0); /* Zero offset in TX buffer, no ranging. */
    dwt_starttx(DWT_START_TX_IMMEDIATE | DWT_RESPONSE_EXPECTED); // immediate TX (response expected - so the receiver will be automatically turned on after TX is done)
}


void v_Uwb_master_tx_timer_handler(void * p_context)
{
    UNUSED_PARAMETER(p_context);

    if (!_sending_attempt && b_Common_uwb_enabled)
    {
        /* send master request 1 */
        // dwt_forcetrxoff();
        v_Uwb_sendInitiatorPoll();
        _sending_attempt = true;
    }
}

#endif
/**
 * @brief Tests the SPI communication between the NRF adn the DW1000 module
 *
 * @return true if the values read correspond to the values written
 * @return false otherwise
 */
static int8_t i8_Uwb_SpiTest()
{   
    dwt_softreset();

    //set spi fast rate 
    v_spi_uwb_set_fast();

    //wait for device to reset
    deca_sleep(2);

    //read device ID
    uint32_t deviceID = dwt_readdevid();
    printf("Device id: %ld \n", deviceID);

    //check device ID
    int err = dwt_check_dev_id();
    APP_ERROR_CHECK(err);

    // read device EUI
    dwt_geteui((uint8_t*)&eui);
    printf("original EUI: %X\n", (uint16_t)eui);

    // set EUI
    dwt_seteui((uint8_t*)&test_eui);
    printf("set EUI: %X\n", (uint16_t)test_eui);

    // get EUI
    eui = 0;
    dwt_geteui((uint8_t*)&eui);
    printf("get EUI: %X\n", (uint16_t)eui);

    if (eui == test_eui)
    {
        return NRF_SUCCESS;
    }
    else
    {
        return NRF_ERROR_BUSY;
    }
}
