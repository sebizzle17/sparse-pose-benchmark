
#define UWB_DEBUG                               0

/* how long after transmitting do we enable RX? */
// #define TX_TO_RX_DELAY_US                      60 // 20 BIT NUMBER  

/* how long after turning on the reciever do we think something is going wrong */
#define RESPONSE_RX_TIMEOUT_US                  50000 

/* how long after receiving the initiator poll, the reponder replies in us*/
#define POLL_RX_TO_RESP_TX_DLY_UUS              650

// #define T_MSG_MS                                5.25

/* initiator transmission interval, in ms*/
#define UWB_TX_TIMER_INTERVAL                   APP_TIMER_TICKS(20)
#define UWB_RX_WATCHDOG_TIMER_INTERVAL          APP_TIMER_TICKS(30)

#define TX_TO_RX_DELAY_US                       60

#define DELAY_REPORT_US                         2200
#define DELAY_REPORT_TIMEUNITS                  DELAY_REPORT_US*128*499.2

/* Default antenna delay values */
#define TX_ANT_DLY 16385
#define RX_ANT_DLY 16385
