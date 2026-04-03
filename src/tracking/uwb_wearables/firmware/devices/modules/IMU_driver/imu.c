/*******************************************************************************
    INCLUDES
*******************************************************************************/
/* SDK includes*/
#include <stdio.h>
#include <string.h>
#include "nrf_delay.h"
#include "nrf_gpio.h"
#include "nrf_drv_gpiote.h"
#include "nrf_queue.h"
#include "app_timer.h"
#include "nrf_drv_timer.h"

/* Project includes */
#include "../../main.h"
#include "../SPI_driver/spi.h"
#include "../Common/common.h"

// #include "../BLE_driver/ble.h"
// #include "../USB_driver/usb.h"

#include "custom_board.h"
#include "madgwickAHRS.h"
#include "lis3mdl.h"
#include "lsm6dsox.h"
#include "imu.h"

/*******************************************************************************
    LOCAL MACRO DEFINITIONS
*******************************************************************************/

#define F_PI 3.141592653589793238462643383279502884197f

#define LSM6DSOX_SPI_READ_MASK          0x80
#define LIS3MD_SPI_WRITE_MASK           0x40
#define LIS3MD_SPI_READ_MASK            0xC0

#define BOOT_TIME 100 // ms

#define IMU_FIFO_BUFFER_SIZE            10  // 10 accel and 10 gyro valuesinclu
#define N_CALIBRATION_MSG               100
#define CALIBRATION_DELAY               10

#define MAG_QUEUE_SIZE                  30

#define MOVING_AVERAGE_LEN              5

/*******************************************************************************
    LOCAL TYPE DEFINITIONS
*******************************************************************************/
/*!
 * @brief Converted accel + gyro + temp data structure
 */
typedef struct
{
    float_t ay;   /* Accel Y data */
    float_t ax;   /* Accel X data */
    float_t az;   /* Accel Z data */
    float_t gx;   /* Gyro X data */
    float_t gy;   /* Gyro Y data */
    float_t gz;   /* Gyro Z data */
    float_t mx;   /* Mag X data */
    float_t my;   /* Mag Y data */
    float_t mz;   /* Mag Z data */
} float_sensors_t;

typedef struct
{
    int16_t ay;   /* Accel Y bias */
    int16_t ax;   /* Accel X bias */
    int16_t az;   /* Accel Z bias */
    int16_t gx;   /* Gyro X bias */
    int16_t gy;   /* Gyro Y bias */
    int16_t gz;   /* Gyro Z bias */
    int16_t mx;   /* Mag X bias */
    int16_t my;   /* Mag Y bias */
    int16_t mz;   /* Mag Z bias */
    int16_t temp; /* Teperature */
} imu_biases_t;

typedef struct __attribute__((__packed__))
{
    uint32_t u32_timestamp;
    uint8_t u8_board_id;
    float_t  f_accel[3];
    float_t  f_gyro[3];
    float_t  f_mag[3];
    uint16_t u16_seq;
} imu_buffer_t; // size : 4 + 1 + 12 + 12 + 12 + 2 =  37 bytes

typedef struct{
    float_t mag_data[3];
} mag_data_t;

/*data type to hold sensor values*/
typedef union
{
    int16_t i16bit[6];
    uint8_t u8bit[12];
} lsm6dsox_6axes_t;

typedef union
{
    int16_t i16bit[3];
    uint8_t u8bit[6];
} lsm6dsox_3axes_t;

/*******************************************************************************
    LOCAL FUNCTION PROTOTYPES
*******************************************************************************/

/* ISR */
void v_imu_interrupt_handler(nrf_drv_gpiote_pin_t pin, nrf_gpiote_polarity_t action);

/* initialisation */
static int8_t lsm6dsox_imu_init();
static int8_t lsm6dsox_fifo_init(uint8_t fifo_size);
static void v_imu_get_sampling_period();

static int8_t lis3mdl_mag_init();

/* Platform interface functions */
static int8_t lsm6dsox_spi_write(uint8_t cs_pin, uint8_t reg_addr, const uint8_t *reg_data, uint8_t length);
static int8_t lsm6dsox_spi_read(uint8_t cs_pin, uint8_t reg_addr, uint8_t *reg_data, uint8_t length);

static int8_t lis3mdl_spi_write(uint8_t cs_pin, uint8_t reg_addr, const uint8_t *reg_data, uint8_t length);
static int8_t lis3mdl_spi_read(uint8_t cs_pin, uint8_t reg_addr, uint8_t *reg_data, uint8_t length);

/* Polling functions */
__attribute__((unused)) static int8_t lsm6dsox_poll_sensors(stmdev_ctx_t *dev, lsm6dsox_6axes_t *sense_data);
static void lis3mdl_poll_sensor(void);

/* FIFO functions */
static int8_t lsm6dsox_fifo_read(stmdev_ctx_t *dev, lsm6dsox_6axes_t *sense_data);

/*******************************************************************************
    LOCAL VARIABLE DECLARATIONS
*******************************************************************************/
static stmdev_ctx_t imu = {0, .handle = IMU0_SS_PIN};
static stmdev_ctx_t mag = {0, .handle = MAG_SS_PIN};

static float_t f_sampling_period_ms = 0;

static imu_biases_t imu_biases = {0};
static lsm6dsox_6axes_t raw_data;
static imu_buffer_t filtered_data;

static float_t f_mag[3] = {0};
static int16_t ai16_mag[3] = {0};

static data_queue_t escaped_imu_data_to_send = {0};

static volatile bool imu_fifo_data_ready;

NRF_QUEUE_DEF(mag_data_t, m_mag_queue, MAG_QUEUE_SIZE, NRF_QUEUE_MODE_NO_OVERFLOW);


/*******************************************************************************
    EXPORTED FUNCTIONS
*******************************************************************************/
void v_Imu_init(void)
{
    nrfx_err_t err_code;

    // /* initialize mag */
    err_code = lis3mdl_mag_init();
    APP_ERROR_CHECK(err_code);
    b_Common_read_mag_flag = false;

    /* initialize imu */
    err_code = lsm6dsox_imu_init();
    APP_ERROR_CHECK(err_code);

    err_code = lsm6dsox_fifo_init(IMU_FIFO_BUFFER_SIZE);
    APP_ERROR_CHECK(err_code);

    /* initilize filtered data struct */
    filtered_data.u8_board_id = DEVICE_ID;
    filtered_data.u16_seq = 0;
    filtered_data.u32_timestamp = 0;
}

void v_Imu_ProcessImu()
{
    if (b_Common_read_mag_flag)
    {
        lis3mdl_poll_sensor();
        b_Common_read_mag_flag = false;
    }
    if (imu_fifo_data_ready)
    {
        nrfx_err_t err_code;
        uint16_t num = 0;
        uint32_t temp_timestamp = 0;
        uint8_t wmflag = 0;

        imu_fifo_data_ready = false;

        /* Read watermark flag */
        err_code = lsm6dsox_fifo_wtm_flag_get(&imu, &wmflag);
        APP_ERROR_CHECK(err_code);

        if (wmflag > 0)
        {
            err_code = lsm6dsox_fifo_data_level_get(&imu, &num);
            APP_ERROR_CHECK(err_code);

            /* Until fifo buffer is empty, read it out */
            while (num > 0)
            {
                /* Get timestamp : samples in fifo need to be "back timestamped " */
                temp_timestamp = u32_Common_get_current_timerstamp();

                filtered_data.u32_timestamp = temp_timestamp - ((num-2)/2 * f_sampling_period_ms); // we need to divide by 2 becaues the fifo buffer ocntains both accelerometer and guroscope data

                /* Read accelerometer data */
                err_code = lsm6dsox_fifo_read(&imu, &raw_data);
                APP_ERROR_CHECK(err_code);

                /* Read gyroscope */
                err_code = lsm6dsox_fifo_read(&imu, &raw_data);
                APP_ERROR_CHECK(err_code);

                /* TODO convert to float (in g ("any calibrated units"), rad/s and xxx ("any calibrated units")) */
                /* also rearrange the axes : rotation of 180 around y axis x -> -x, z = -z*/
                filtered_data.f_accel[0] = lsm6dsox_from_fs8_to_mg(raw_data.i16bit[0]) / 1000.0f;
                filtered_data.f_accel[1] = lsm6dsox_from_fs8_to_mg(raw_data.i16bit[1]) / 1000.0f;
                filtered_data.f_accel[2] = lsm6dsox_from_fs8_to_mg(raw_data.i16bit[2]) / 1000.0f;

                filtered_data.f_gyro[0] = lsm6dsox_from_fs2000_to_mdps(raw_data.i16bit[3]) * F_PI / (180 * 1000);
                filtered_data.f_gyro[1] = lsm6dsox_from_fs2000_to_mdps(raw_data.i16bit[4]) * F_PI / (180 * 1000);
                filtered_data.f_gyro[2] = lsm6dsox_from_fs2000_to_mdps(raw_data.i16bit[5]) * F_PI / (180 * 1000);

                /* retrieve mag data */
                if(!nrf_queue_is_empty(&m_mag_queue))
                {
                    nrf_queue_pop(&m_mag_queue, f_mag);
                    // don't reset: if no new data is avaialable it will just copy the same value as before
                }

                /* pack filtered data struct */
                filtered_data.f_mag[0] = f_mag[0];
                filtered_data.f_mag[1] = f_mag[1];
                filtered_data.f_mag[2] = f_mag[2];
                filtered_data.u16_seq++;

                escaped_imu_data_to_send.u8_length = u8_Common_HDLCFrame((uint8_t*)&filtered_data,(uint8_t) sizeof(filtered_data), &escaped_imu_data_to_send.u8_data[0]);

                /* queue data */
                if (e_Common_device_state == DEVICE_STREAMING)
                {
                    if (nrf_queue_is_full(p_to_data_queue))
                    {
                        // if the queue is full, discard the oldest item
                        nrf_queue_pop(p_to_data_queue, NULL);
                    }
                    err_code = nrf_queue_push(p_to_data_queue, &escaped_imu_data_to_send);
                    APP_ERROR_CHECK(err_code);
                }

                /* reset the holding buffer */
                memset(&escaped_imu_data_to_send, 0x00, sizeof(escaped_imu_data_to_send));
                num = num - 2;
            }
        }
    }
}

/*******************************************************************************
    INTERRUPT SERVICE ROUTINES
*******************************************************************************/
void v_imu_interrupt_handler(nrf_drv_gpiote_pin_t pin, nrf_gpiote_polarity_t action)
{
    imu_fifo_data_ready = true;
}

/*******************************************************************************
    STATIC FUNCTIONS
*******************************************************************************/
static int8_t lsm6dsox_imu_init()
{
    uint8_t whoamI, rst;
    nrfx_err_t err_code = 0;

    imu.write_reg = lsm6dsox_spi_write;
    imu.read_reg = lsm6dsox_spi_read;

    /* Check device ID */
    nrf_gpio_cfg_output(imu.handle);
    err_code = lsm6dsox_device_id_get(&imu, &whoamI);

    while (whoamI != LSM6DSOX_ID)
    {
        nrf_delay_ms(10);
        // printf("Wrong device ID: %d detected, %d expected\n", whoamI, LSM6DSOX_ID);
        err_code = lsm6dsox_device_id_get(&imu, &whoamI);
        nrf_gpio_pin_toggle(LED_R);
    }
    nrf_gpio_pin_clear(LED_G);

    // printf("FOUND IMU\n");
    nrf_delay_ms(10);

    /* Restore default configuration */
    err_code = lsm6dsox_reset_set(&imu, PROPERTY_ENABLE);

    do
    {
        err_code = lsm6dsox_reset_get(&imu, &rst);
    } while (rst);

    /* Disable I3C interface */
    err_code = lsm6dsox_i3c_disable_set(&imu, LSM6DSOX_I3C_DISABLE);

    /* Enable Block Data Update */
    err_code = lsm6dsox_block_data_update_set(&imu, PROPERTY_ENABLE);

    /* Set Output Data Rate */
    err_code = lsm6dsox_xl_data_rate_set(&imu, LSM6DSOX_XL_ODR_1667Hz);
    err_code = lsm6dsox_gy_data_rate_set(&imu, LSM6DSOX_GY_ODR_1667Hz);

    /* Set full scale */
    err_code = lsm6dsox_xl_full_scale_set(&imu, LSM6DSOX_8g);
    err_code = lsm6dsox_gy_full_scale_set(&imu, LSM6DSOX_2000dps);

    /* Configure filtering chain(No aux interface)
     * Accelerometer - LPF1 + LPF2 path */
    err_code = lsm6dsox_xl_hp_path_on_out_set(&imu, LSM6DSOX_LP_ODR_DIV_20);
    err_code = lsm6dsox_xl_filter_lp2_set(&imu, PROPERTY_ENABLE);

    return err_code;
}

static int8_t lsm6dsox_fifo_init(uint8_t fifo_size)
{

    nrfx_err_t err_code = 0;

    /*Configure GPIO for onboard LSM6DSOX IMU interrupt */
    nrf_drv_gpiote_in_config_t in_config = GPIOTE_CONFIG_IN_SENSE_LOTOHI(true);
    in_config.pull = NRF_GPIO_PIN_PULLDOWN;

    err_code = nrf_drv_gpiote_in_init(IMU0_INT_PIN, &in_config, v_imu_interrupt_handler);
    APP_ERROR_CHECK(err_code);

    nrf_drv_gpiote_in_event_enable(IMU0_INT_PIN, true);

    /* Set FIFO watermark (number of unread sensor data TAG + 6 bytes stored in FIFO) to 10 samples */
    /* 10 samples: 5*accel + 5*gyro*/
    err_code = lsm6dsox_fifo_watermark_set(&imu, fifo_size);

    /*FIFO watermark interrupt routed on INT1 pin*/
    lsm6dsox_pin_int1_route_t int1_route;

    lsm6dsox_pin_int1_route_get(&imu, &int1_route);
    int1_route.fifo_th = PROPERTY_ENABLE;
    lsm6dsox_pin_int1_route_set(&imu, int1_route);

    /* Set FIFO batch XL/Gyro ODR to 104Hz */
    err_code = lsm6dsox_fifo_xl_batch_set(&imu, LSM6DSOX_XL_BATCHED_AT_208Hz);
    err_code = lsm6dsox_fifo_gy_batch_set(&imu, LSM6DSOX_GY_BATCHED_AT_208Hz);

    // err_code = lsm6dsox_fifo_xl_batch_set(&imu, LSM6DSOX_XL_BATCHED_AT_104Hz);
    // err_code = lsm6dsox_fifo_gy_batch_set(&imu, LSM6DSOX_GY_BATCHED_AT_104Hz);

    /* Set FIFO mode to Stream mode (aka Continuous Mode) */
    err_code = lsm6dsox_fifo_mode_set(&imu, LSM6DSOX_FIFO_MODE);

    /* Set Output Data Rate */
    // err_code = lsm6dsox_xl_data_rate_set(&imu, LSM6DSOX_XL_ODR_208Hz);
    // err_code = lsm6dsox_gy_data_rate_set(&imu, LSM6DSOX_GY_ODR_208Hz);

    err_code = lsm6dsox_xl_data_rate_set(&imu, LSM6DSOX_XL_ODR_104Hz);
    err_code = lsm6dsox_gy_data_rate_set(&imu, LSM6DSOX_GY_ODR_104Hz);


    v_imu_get_sampling_period();

    return err_code;
}

static int8_t lis3mdl_mag_init(){

    uint8_t whoamI, rst;
    nrfx_err_t err_code = 0;

    mag.write_reg = lis3mdl_spi_write;
    mag.read_reg = lis3mdl_spi_read;

    /* Check device ID */
    nrf_gpio_cfg_output(mag.handle);
    err_code = lis3mdl_device_id_get(&mag, &whoamI);

    while (whoamI != LIS3MDL_ID)
    {
        nrf_delay_ms(10);
        // printf("Wrong device ID: %d detected, %d expected\n", whoamI, LIS3MDL_ID);
        err_code = lis3mdl_device_id_get(&mag, &whoamI);
        nrf_gpio_pin_toggle(LED_R);
    }
    nrf_gpio_pin_clear(LED_G);

    nrf_delay_ms(1);

    /* Restore default configuration */
    err_code = lis3mdl_reset_set(&mag, PROPERTY_ENABLE);

    do {
        lis3mdl_reset_get(&mag, &rst);
    } while (rst);

    /* Enable Block Data Update */
    err_code = lis3mdl_block_data_update_set(&mag, PROPERTY_ENABLE);
    /* Set Output Data Rate */
    err_code = lis3mdl_data_rate_set(&mag, LIS3MDL_UHP_80Hz);
    /* Set full scale */
    err_code = lis3mdl_full_scale_set(&mag, LIS3MDL_8_GAUSS);
    /* Disable temperature sensor */
    err_code = lis3mdl_temperature_meas_set(&mag, PROPERTY_DISABLE);

    /* Set device in continuous mode */
    err_code = lis3mdl_operating_mode_set(&mag, LIS3MDL_CONTINUOUS_MODE);

    /* Set device in continuous mode */
    lis3mdl_md_t val;
    err_code = lis3mdl_operating_mode_get(&mag, &val);
        printf("mag mode : %d\n", val);
    nrf_delay_ms(1);

    return err_code;
}


/**
 * @brief  wrapper for LSM6DSOX SPI Write
 *
 * @param cs_pin : chip select pin
 * @param reg_addr : target register
 * @param reg_data : data to write
 * @param length : length of data to write
 * @return int8_t
 */
static int8_t lsm6dsox_spi_write(uint8_t cs_pin, uint8_t reg_addr, const uint8_t *reg_data, uint8_t length)
{
    /* The length here is the total length of data + register (apparently)*/
    return spi_write_0(cs_pin, &reg_addr, 1, (uint8_t *)reg_data, length - 1);
}

/**
 * @brief<wrapper for LSM6DSOX SPI Read
 *
 * @param cs_pin
 * @param reg_addr
 * @param reg_data
 * @param length
 * @return int8_t
 */
static int8_t lsm6dsox_spi_read(uint8_t cs_pin, uint8_t reg_addr, uint8_t *reg_data, uint8_t length)
{
    uint8_t read_addr = reg_addr + LSM6DSOX_SPI_READ_MASK;
    uint8_t temp_buff[length + sizeof(reg_addr)];
    int8_t ret;

    ret = spi_read_0(cs_pin, &read_addr, 1, temp_buff, length + 1);
    /* The first byte on MISO line is always 0, as it happens at the same time as the write byte */
    /* It needs to be discarded */
    for (int indx = 0; indx < length; indx++)
    {
        /* Parsing and storing the valid data */
        reg_data[indx] = temp_buff[indx + 1];
    }

    return ret;
}


/**
 * @brief wrapper for LIS3MD SPI write
 *
 * @param cs_pin
 * @param reg_addr
 * @param reg_data
 * @param length
 * @return int8_t
 */
static int8_t lis3mdl_spi_write(uint8_t cs_pin, uint8_t reg_addr, const uint8_t *reg_data, uint8_t length)
{
    /* add write mask */
    uint8_t write_addr = reg_addr | LIS3MD_SPI_WRITE_MASK;
    /* The length here is the total length of data + register (apparently)*/
    return spi_write_0(cs_pin, &write_addr, 1, (uint8_t *)reg_data, length - 1);
}

static int8_t lis3mdl_spi_read(uint8_t cs_pin, uint8_t reg_addr, uint8_t *reg_data, uint8_t length){

    uint8_t read_addr = reg_addr + LIS3MD_SPI_READ_MASK;
    uint8_t temp_buff[length + sizeof(reg_addr)];
    int8_t ret;

    ret = spi_read_0(cs_pin, &read_addr, 1, temp_buff, length + 1);
    /* The first byte on MISO line is always 0, as it happens at the same time as the write byte */
    /* It needs to be discarded */
    for (int indx = 0; indx < length; indx++)
    {
        /* Parsing and storing the valid data */
        reg_data[indx] = temp_buff[indx + 1];
    }
    return ret;
}

__attribute__((unused)) static int8_t lsm6dsox_poll_sensors(stmdev_ctx_t *dev, lsm6dsox_6axes_t *sense_data)
{
    nrfx_err_t err_code = 0;

    // TODO: make this cleaner by defining a struct to pass to the function
    uint8_t data_ready;
    int16_t data_raw[3];
    int16_t data_raw_temperature;

    err_code = lsm6dsox_xl_flag_data_ready_get(dev, &data_ready);
    // TODO: add timeout;
    if (data_ready)
    {

        err_code = lsm6dsox_acceleration_raw_get(dev, data_raw);
        sense_data->i16bit[0] = data_raw[0];
        sense_data->i16bit[1] = data_raw[1];
        sense_data->i16bit[2] = data_raw[2];
    }

    err_code = lsm6dsox_gy_flag_data_ready_get(dev, &data_ready);
    // TODO: add timeout;
    if (data_ready)
    {
        err_code = lsm6dsox_angular_rate_raw_get(dev, data_raw);
        sense_data->i16bit[3] = data_raw[0];
        sense_data->i16bit[4] = data_raw[1];
        sense_data->i16bit[5] = data_raw[2];
    }

    err_code = lsm6dsox_temp_flag_data_ready_get(dev, &data_ready);
    // TODO: add timeout
    if (data_ready)
    {
        err_code = lsm6dsox_temperature_raw_get(dev, &data_raw_temperature);
        // The current data type doesn't hold tempertaure data.
    }
    return err_code;
}

static int8_t lsm6dsox_fifo_read(stmdev_ctx_t *dev, lsm6dsox_6axes_t *sense_data)
{

    nrfx_err_t err_code = 0;

    lsm6dsox_fifo_tag_t reg_tag;
    lsm6dsox_3axes_t dummy;
    lsm6dsox_3axes_t accel_raw;
    lsm6dsox_3axes_t gyro_raw;
    /* Read FIFO tag */
    err_code = lsm6dsox_fifo_sensor_tag_get(dev, &reg_tag);

    switch (reg_tag)
    {

    case LSM6DSOX_XL_NC_TAG:
        memset(accel_raw.u8bit, 0x00, 3 * sizeof(int16_t));
        err_code = lsm6dsox_fifo_out_raw_get(dev, accel_raw.u8bit);
        sense_data->i16bit[0] = accel_raw.i16bit[0];
        sense_data->i16bit[1] = accel_raw.i16bit[1];
        sense_data->i16bit[2] = accel_raw.i16bit[2];
        break;

    case LSM6DSOX_GYRO_NC_TAG:
        memset(gyro_raw.u8bit, 0x00, 3 * sizeof(int16_t));
        err_code = lsm6dsox_fifo_out_raw_get(dev, gyro_raw.u8bit);
        sense_data->i16bit[3] = gyro_raw.i16bit[0];
        sense_data->i16bit[4] = gyro_raw.i16bit[1];
        sense_data->i16bit[5] = gyro_raw.i16bit[2];
        break;

    default:
        /* Flush unused samples */
        memset(dummy.u8bit, 0x00, 3 * sizeof(int16_t));
        err_code = lsm6dsox_fifo_out_raw_get(dev, dummy.u8bit);
        break;
    }
    return err_code;
}

static void v_imu_get_sampling_period()
{

    lsm6dsox_bdr_xl_t accel_rate;
    lsm6dsox_fifo_xl_batch_get(&imu, &accel_rate);

    lsm6dsox_bdr_gy_t gyro_rate;
    lsm6dsox_fifo_gy_batch_get(&imu, &gyro_rate);

    /* these two rates's enums should match */
    if(( uint8_t) accel_rate != (uint8_t) gyro_rate)
    {
        f_sampling_period_ms = 0.0f;
    }

    switch (accel_rate)
    {
    case LSM6DSOX_XL_NOT_BATCHED:
        /* code */
        f_sampling_period_ms = 0.0f;
        break;

    case LSM6DSOX_XL_BATCHED_AT_12Hz5:
        f_sampling_period_ms = 1000.0 / 12.5;
        break;

    case LSM6DSOX_XL_BATCHED_AT_26Hz:
        f_sampling_period_ms = 1000.0 / 26.0;
        break;

    case LSM6DSOX_XL_BATCHED_AT_52Hz:
        f_sampling_period_ms = 1000.0 / 52.0;
        break;

    case LSM6DSOX_XL_BATCHED_AT_104Hz:
        f_sampling_period_ms = 1000.0 / 104.0;

        break;

    case LSM6DSOX_XL_BATCHED_AT_208Hz:
        f_sampling_period_ms = 1000.0 / 208.0;
        break;

    case LSM6DSOX_XL_BATCHED_AT_417Hz:
        f_sampling_period_ms = 1000.0 / 417.0;
        break;

    case LSM6DSOX_XL_BATCHED_AT_833Hz:
        f_sampling_period_ms = 1000.0 / 833.0;
        break;

    case LSM6DSOX_XL_BATCHED_AT_1667Hz:
        f_sampling_period_ms = 1000.0 / 1667.0;
        break;

    case LSM6DSOX_XL_BATCHED_AT_3333Hz:
        f_sampling_period_ms = 1000.0 / 3333.0;
        break;

    case LSM6DSOX_XL_BATCHED_AT_6667Hz:
        f_sampling_period_ms = 1000.0 / 6667.0;
        break;

    case LSM6DSOX_XL_BATCHED_AT_6Hz5:
        f_sampling_period_ms = 1000.0 / 6.5;
        break;

    default:
        f_sampling_period_ms = 0.0f;
        break;
    }

}

float_t moving_average(nrf_queue_t const *p_queue, float_t new_value)
{
    nrfx_err_t err_code;
    float_t average = 0;
    float_t element = 0;

    if(nrf_queue_is_full(p_queue))
    {
        /* if the queue is full, remove the oldest element*/
        err_code = nrf_queue_pop(p_queue, NULL);
        APP_ERROR_CHECK(err_code);
    }

    /* add new element */
    err_code = nrf_queue_push(p_queue, &new_value);
    APP_ERROR_CHECK(err_code);

    /* sum all elements in the queue */
    for (uint8_t u8_i = 0; u8_i < MOVING_AVERAGE_LEN; u8_i ++)
    {
        err_code = nrf_queue_peek(p_queue, &element);
        APP_ERROR_CHECK(err_code);

        average += element;
    }

    /* get average */
    average =  average / nrf_queue_utilization_get(p_queue);
    return average;
}

static void lis3mdl_poll_sensor(void){

    // uint8_t is_available;

    // /* Read output only if new value is available */
    // lis3mdl_mag_data_ready_get(&mag, &is_available);

    // if (is_available) {
    //     nrf_gpio_pin_toggle(LED_2);

        ret_code_t err_code;
        float_t f_mag_mG[3]={0};

        /* clear magnetic field data */
        memset(ai16_mag, 0x00, sizeof(ai16_mag));

        /* Read magnetic field data */
        err_code = lis3mdl_magnetic_raw_get(&mag, ai16_mag);

        /* Convert to uT : 1G = 100 uT*/
        f_mag_mG[0] = 100 * lis3mdl_from_fs8_to_gauss(ai16_mag[0]);
        f_mag_mG[1] = 100 * lis3mdl_from_fs8_to_gauss(ai16_mag[1]);
        f_mag_mG[2] = 100 * lis3mdl_from_fs8_to_gauss(ai16_mag[2]);

        // printf("mag data: %f, %f, %f\n", f_mag_mG[0],  f_mag_mG[1],  f_mag_mG[2]);
        if (nrf_queue_is_full(&m_mag_queue))
        {
            // if the queue is full, discard the oldest item
            nrf_queue_pop(&m_mag_queue, NULL);
        }
        err_code = nrf_queue_push(&m_mag_queue, f_mag_mG);
        // (void)err_code;
        APP_ERROR_CHECK(err_code);

    // }
}
