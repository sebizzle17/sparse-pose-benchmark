/*******************************************************************************
    INCLUDES
*******************************************************************************/
#include "nrf_delay.h"
#include "nrf_gpio.h"
#include "nrf_drv_spi.h"
#include "nrf_log.h"
#include "nrf_log_ctrl.h"
#include "nrf_log_default_backends.h"

/* Project includes */
#include "../config/custom_board.h"
#include "spi.h"

/*******************************************************************************
    LOCAL MACRO DEFINITIONS
*******************************************************************************/

/*! SPI instance index. */
#define SPI_INSTANCE_0  0
#define SPI_INSTANCE_1  1

/*******************************************************************************
    LOCAL TYPE DEFINITIONS
*******************************************************************************/

/*******************************************************************************
    LOCAL FUNCTION PROTOTYPES
*******************************************************************************/
static void spi_event_handler_0(nrf_drv_spi_evt_t const * p_event, void * p_context);

/*******************************************************************************
    LOCAL VARIABLE DECLARATIONS
*******************************************************************************/
const nrf_drv_spi_t spi_instance_0;
const nrf_drv_spi_t spi_instance_1;

const nrf_drv_spi_t spi_instance_0 = NRF_DRV_SPI_INSTANCE(SPI_INSTANCE_0);  /**< SPI instance. */
const nrf_drv_spi_t spi_instance_1 = NRF_DRV_SPI_INSTANCE(SPI_INSTANCE_1);  /**< SPI instance. */

static volatile bool spi_xfer_done_0;

static nrf_drv_spi_config_t spi_config_0 = NRF_DRV_SPI_DEFAULT_CONFIG;
static nrf_drv_spi_config_t spi_config_1 = NRF_DRV_SPI_DEFAULT_CONFIG;

uint8_t uwb_tx_buf [255];
uint8_t uwb_rx_buf [255];

/*******************************************************************************
    EXPORTED FUNCTIONS
*******************************************************************************/
/*********************** spi_init ******************************************//**
@brief Function for initialization of SPI bus.
@return 0 if ok, error code otherwise.
*******************************************************************************/
void v_spi_init()
{
    ret_code_t ret = 0;

    /* Configure and set all the Chip select pins */
    /* This ensures the different devices on the SPI bus don't interfere with each other */
    nrf_gpio_cfg_output (IMU0_SS_PIN);
    nrf_gpio_cfg_output (MAG_SS_PIN);
    nrf_gpio_cfg_output (BARO_SS_PIN);
    nrf_gpio_cfg_output (UWB_SS_PIN);

    nrf_gpio_pin_set(IMU0_SS_PIN);
    nrf_gpio_pin_set(MAG_SS_PIN);
    nrf_gpio_pin_set(BARO_SS_PIN);
    nrf_gpio_pin_set(UWB_SS_PIN);

    /* Configure the SPI 0 peripheral */
    spi_config_0.frequency = NRF_SPI_FREQ_8M;
    spi_config_0.mode = NRF_DRV_SPI_MODE_0;  /* All the sensors on the board are compatible with SPI modes 0 and 3*/
    spi_config_0.ss_pin   = NRF_DRV_SPI_PIN_NOT_USED; /* Toggling the appropriate chip select pin is done in the read/write functions*/
    spi_config_0.miso_pin = SPI0_MISO_PIN;
    spi_config_0.mosi_pin = SPI0_MOSI_PIN;
    spi_config_0.sck_pin  = SPI0_SCK_PIN;
    spi_config_0.orc = 0xFF;
    spi_config_0.bit_order = NRF_DRV_SPI_BIT_ORDER_MSB_FIRST;
    spi_config_0.irq_priority =  APP_IRQ_PRIORITY_LOW;

    /* Initialize the SPI 0 peripheral in non blocking mode
    * NOTE: we are defining an event handler so SPI is implementing in non-blocking mode, and we need to check
    * for transfer completion */
    ret |= nrf_drv_spi_init(&spi_instance_0, &spi_config_0, spi_event_handler_0, NULL);
    APP_ERROR_CHECK(ret);

    /* Configure the SPI 1 peripheral */
    spi_config_1.frequency = NRF_SPI_FREQ_2M;
    spi_config_1.mode = NRF_DRV_SPI_MODE_0;  /* All the sensors on the board are compatible with SPI modes 0 and 3*/
    spi_config_1.ss_pin   = NRF_DRV_SPI_PIN_NOT_USED; /* Toggling the appropriate chip select pin is done in the read/write functions*/
    spi_config_1.miso_pin = SPI1_MISO_PIN;
    spi_config_1.mosi_pin = SPI1_MOSI_PIN;
    spi_config_1.sck_pin  = SPI1_SCK_PIN;
    spi_config_1.orc = 0xFF;
    spi_config_1.bit_order = NRF_DRV_SPI_BIT_ORDER_MSB_FIRST;
    spi_config_1.irq_priority =  APP_IRQ_PRIORITY_LOW;

    /* Initialize the SPI 1 peripheral in blocking mode */
    ret |= nrf_drv_spi_init(&spi_instance_1, &spi_config_1, NULL, NULL);
    APP_ERROR_CHECK(ret);
}

/*********************** spi_uninit ****************************************//**
@brief Function for de-initialization of SPI bus.
@return None
*******************************************************************************/
void v_spi_uninit()
{
    nrf_drv_spi_uninit(&spi_instance_0);
    nrf_drv_spi_uninit(&spi_instance_1);

}

/*********************** spi_setrate ***************************************//**
 @brief Function to change the frequency of the SPI bus
 @param rate: new SPI rate.
 @return None
*******************************************************************************/
int8_t spi_setrate_0(nrf_drv_spi_frequency_t rate )
{
    nrf_drv_spi_uninit(&spi_instance_0);
    spi_config_0.frequency = rate;
    ret_code_t ret = nrf_drv_spi_init(&spi_instance_0, &spi_config_0, spi_event_handler_0, NULL);
    return (int8_t)ret;
}

int8_t spi_setrate_1(nrf_drv_spi_frequency_t rate )
{
    nrf_drv_spi_uninit(&spi_instance_1);
    spi_config_1.frequency = rate;
    ret_code_t ret = nrf_drv_spi_init(&spi_instance_1, &spi_config_1, NULL, NULL);
    return (int8_t)ret;
}

void v_spi_uwb_set_slow()
{
    nrf_drv_spi_uninit(&spi_instance_1);
    spi_config_1.frequency = NRF_SPI_FREQ_2M;
    ret_code_t ret = nrf_drv_spi_init(&spi_instance_1, &spi_config_1, NULL, NULL);
    APP_ERROR_CHECK(ret);
}

void v_spi_uwb_set_fast()
{
    nrf_drv_spi_uninit(&spi_instance_1);
    spi_config_1.frequency = NRF_SPI_FREQ_8M;
    ret_code_t ret = nrf_drv_spi_init(&spi_instance_1, &spi_config_1, NULL, NULL);
    APP_ERROR_CHECK(ret);
}

/*********************** spi_read ******************************************//**
 @brief Generic SPI read function.
 @param cs_pin : chip select pin of the target slave
 @param reg_addr: target register address
 @param reg_data: pointer to the data register
 @param length: target data length
 @return 0 if ok, otherwise errorcode
*******************************************************************************/
int8_t spi_read_0(uint8_t cs_pin, uint8_t* reg_addr, uint8_t addr_len, uint8_t *reg_data, uint8_t length)
{
    ret_code_t ret = NRF_ERROR_BUSY;
    spi_xfer_done_0 = false;

    nrf_gpio_pin_clear(cs_pin);

    ret =  nrf_drv_spi_transfer(&spi_instance_0, reg_addr, addr_len, reg_data, length);
    while(!spi_xfer_done_0)
    {
        __WFE();
    }
    nrf_gpio_pin_set(cs_pin);

    return ret;
}

int8_t spi_read_1(uint8_t cs_pin, uint8_t* reg_addr, uint8_t addr_len, uint8_t *reg_data, uint8_t length)
{
    ret_code_t ret = NRF_ERROR_BUSY;
    nrf_gpio_pin_clear(cs_pin);

    ret =  nrf_drv_spi_transfer(&spi_instance_1, reg_addr, addr_len, reg_data, length);

    nrf_gpio_pin_set(cs_pin);

    return ret;
}

int8_t uwb_spi_read(uint8_t cs_pin,
                uint16_t        headerLength,
                const uint8_t * headerBuffer,
                uint16_t        readLength,
                uint8_t       * readBuffer)
{
    ret_code_t ret = NRF_ERROR_BUSY;

    uint8_t length = headerLength + readLength;

    memset(&uwb_rx_buf[0], 0, length);
    memset(&uwb_tx_buf[0], 0, length);
    memcpy(&uwb_tx_buf[0], headerBuffer, headerLength);

    nrf_gpio_pin_clear(cs_pin);
    ret =  nrf_drv_spi_transfer(&spi_instance_1, uwb_tx_buf, length, uwb_rx_buf, length);
    nrf_gpio_pin_set(cs_pin);

    /* The first n = header_length bytes on MISO line is always 0, as it happens at the same time as the write byte */
    /* They need to be discarded */
    for (int indx = 0; indx < length; indx++)
    {
        /* Parsing and storing the valid data */
        readBuffer[indx] = uwb_rx_buf[indx + headerLength];
    }

    return ret;
}

/*********************** spi_write ******************************************//**
 @brief Generic SPI write function.
 @param cs_pin : chip select pin of the target slave
 @param reg_addr: target register address
 @param reg_data: pointer to the data register
 @param length: target data length
 @return 0 if ok, otherwise errorcode
*******************************************************************************/
int8_t spi_write_0(uint8_t cs_pin, uint8_t *reg_addr, uint8_t addr_len , uint8_t *reg_data, uint8_t data_len)
{
    ret_code_t ret = NRF_ERROR_BUSY;
    uint8_t length = data_len + addr_len;
    /* This makes sure the data we are writing is in RAM because EasyDMA doesn't work on data stored in flash */
    uint8_t temp_buff[length];
    memcpy(temp_buff, reg_addr, addr_len);
    memcpy(&temp_buff[addr_len], reg_data, data_len);

    nrf_gpio_pin_clear(cs_pin);

    spi_xfer_done_0 = false;
    // ret= nrf_drv_spi_transfer(&spi_instance, &reg_addr, 1, NULL, 0);
    ret = nrf_drv_spi_transfer(&spi_instance_0, temp_buff, length, NULL, 0);
    while(!spi_xfer_done_0)
    {
        __WFE(); /** @todo figure if this is blocking or non blocking in FreeRTOS contexts */
    }
    nrf_gpio_pin_set(cs_pin);

    return ret;
}

int8_t spi_write_1(uint8_t cs_pin, uint8_t *reg_addr, uint8_t addr_len , uint8_t *reg_data, uint8_t data_len)
{
    ret_code_t ret = NRF_ERROR_BUSY;
    uint8_t length = data_len + addr_len;
    /* This makes sure the data we are writing is in RAM because EasyDMA doesn't work on data stored in flash */
    uint8_t temp_buff[length];
    memcpy(temp_buff, reg_addr, addr_len);
    memcpy(&temp_buff[addr_len], reg_data, data_len);

    nrf_gpio_pin_clear(cs_pin);

    ret = nrf_drv_spi_transfer(&spi_instance_1, temp_buff, length, NULL, 0);

    nrf_gpio_pin_set(cs_pin);

    return ret;
}

int8_t uwb_spi_write(uint8_t cs_pin,
               uint16_t           headerLength,
               const    uint8_t * headerBuffer,
               uint16_t           bodyLength,
               const    uint8_t * bodyBuffer)
{
    ret_code_t ret = NRF_ERROR_BUSY;

    memcpy(&uwb_tx_buf[0], headerBuffer, headerLength);
    memcpy(&uwb_tx_buf[headerLength], bodyBuffer, bodyLength);

    uint8_t length = headerLength + bodyLength;

    nrf_gpio_pin_clear(cs_pin);

    ret = nrf_drv_spi_transfer(&spi_instance_1, uwb_tx_buf, length, NULL, 0);

    nrf_gpio_pin_set(cs_pin);

    return ret;
}

int8_t uwb_spi_write_crc(uint8_t cs_pin,
               uint16_t           headerLength,
               const    uint8_t * headerBuffer,
               uint16_t           bodyLength,
               const    uint8_t * bodyBuffer,
               uint8_t crc8)
{
    ret_code_t ret = NRF_ERROR_BUSY;

    memcpy(&uwb_tx_buf[0], headerBuffer, headerLength);
    memcpy(&uwb_tx_buf[headerLength], bodyBuffer, bodyLength);
    uwb_tx_buf[headerLength + bodyLength]= crc8;

    uint8_t length = headerLength + bodyLength + sizeof(crc8);

    nrf_gpio_pin_clear(cs_pin);

    ret = nrf_drv_spi_transfer(&spi_instance_1, uwb_tx_buf, length, NULL, 0);

    nrf_gpio_pin_set(cs_pin);

    return ret;
}

/*******************************************************************************
    INTERRUPT SERVICE ROUTINES
*******************************************************************************/

/*********************** spi_event_handler *********************************//**
@brief SPI user event  handler
@return None.
*******************************************************************************/
static void spi_event_handler_0(nrf_drv_spi_evt_t const * p_event,
                       void *                    p_context)
{
    spi_xfer_done_0 = true;
}

/*******************************************************************************
    STATIC FUNCTIONS
*******************************************************************************/
