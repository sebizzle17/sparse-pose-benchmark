/* SETTINGS FILE */
#ifndef DEVICE_ID
#define DEVICE_ID  0
#endif

 // max = 16 ; n_devices-1
#ifndef MAX_NUM_OF_UWB_SLAVES 
#define MAX_NUM_OF_UWB_SLAVES  11
#endif

/* DO NOT TOUCH */
#define BROADCAST_ID 9


#if DEVICE_ID == 0
    #define BUILD_UWB_SLAVE 0
#else
    #define BUILD_UWB_SLAVE 1
#endif

#if DEVICE_ID == 0
    #define UWB_DEVICE_NAME "UWB_DEVICE_0"
#elif DEVICE_ID == 1
    #define UWB_DEVICE_NAME "UWB_DEVICE_1"
#elif DEVICE_ID == 2
    #define UWB_DEVICE_NAME "UWB_DEVICE_2"
#elif DEVICE_ID == 3
    #define UWB_DEVICE_NAME "UWB_DEVICE_3"
#elif DEVICE_ID == 4
    #define UWB_DEVICE_NAME "UWB_DEVICE_4"
#elif DEVICE_ID == 5
    #define UWB_DEVICE_NAME "UWB_DEVICE_5"
#elif DEVICE_ID == 6
    #define UWB_DEVICE_NAME "UWB_DEVICE_6"
#elif DEVICE_ID == 7
    #define UWB_DEVICE_NAME "UWB_DEVICE_7"
#elif DEVICE_ID == 8
    #define UWB_DEVICE_NAME "UWB_DEVICE_8"
#elif DEVICE_ID == 9
    #define UWB_DEVICE_NAME "UWB_DEVICE_9"
#elif DEVICE_ID == 10
    #define UWB_DEVICE_NAME "UWB_DEVICE_10"
#elif DEVICE_ID == 11
    #define UWB_DEVICE_NAME "UWB_DEVICE_11"
// ... and so on for other device IDs
#else
    #define UWB_DEVICE_NAME "UWB_DEVICE_0"
    #error "Unsupported DEVICE_ID"
#endif