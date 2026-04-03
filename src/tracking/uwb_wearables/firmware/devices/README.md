# IMU-UWB pose estimation wearables firmware

## Features
* IMU + mag: 104Hz accel, gyro and magnetometer.
* UWB: 40Hz, single sided TWR, requires all devices with a device ID smaller than the max number desired to be there, fixed ranging order. Ex: if you want 6 devices you need to use devices 0 to 5, if device 4 is missing, you will only get data for devices 0 to 3.
* Also sends statistics: RSSI strength with receiver, battery level, UWB module temperature and voltage.

## Dependencies
* install GCC  [link](https://developer.arm.com/downloads/-/gnu-rm), choose 9-2019-q4-major (9.3.1)
* install nRF command line tools [link](https://www.nordicsemi.com/Products/Development-tools/nRF-Command-Line-Tools),
 make sure to also install the included SEGGER Jlink packages and that all of them are accessible as environment variables
* install nRF5 sdk 17.0.2 [link](https://www.nordicsemi.com/Products/Development-software/nRF5-SDK/Download#infotabs)
* Update GCC path in the nrf5 sdk: in `nRF5_SDK/components/toolchain/gcc`
    * `Makefile.posix` if you are on linux
    * `Makefile.windows` if you are on Windows

* [installation Tutorial](https://www.justinmklam.com/posts/2019/04/vscode-nrf52/)

## How to program
1) On a new board, make sure to flash the bootloader using the SWD port
```
make flash_bootloader
```

2) Once the bootloader is flashed, you can upload new firmware over USB. First put the device into bootloader mode by pressing the button closest to the USB port. Then use the following to program the device, changing the port name and device id as you need
```
make dfu_upload DEVICE_ID=0 PORT=/dev/ttyACM0
```

3) When the device is done programming it reboots into the new firmware. If you press the bootloader button by mistake just power cycle the device to reboot into firmware and exit bootloader mode.

4) If you are not comfortable using command line, you can use [nrfConnect for Desktop](https://www.nordicsemi.com/Products/Development-tools/nRF-Connect-for-Desktop) to upload the compiled dfu packages, just follow this [tutorial](https://devzone.nordicsemi.com/f/nordic-q-a/84027/nrf-connect-for-desktop-programmer-v2-2-0-and-heart-rate-monitor-demo/351613)

5) Precompiled DFU packages are available in the binaries folder to flash directly.