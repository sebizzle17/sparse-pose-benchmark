# UWB wearables for pose estimation

This repository contains hardware, firmware and data recording resources for IMU-UWB wearables.

![IIP](https://github.com/user-attachments/assets/eeedad86-c0f0-443b-8ccb-be11c9fc13ff)

## Hardware
KiCad files for all hardware:
* A main board called `siplab_wristband` has the NRF52840 microcontroller,  IMU and magnetometer. It's used for both the wearable devices and receivers.
* A UWB adaptor board for the DWM3000 with a dedicated voltage regulator.

STL files for the casings are [here](https://drive.google.com/drive/folders/1sKJavGk20yUecsSFbg0NuZ6T-dO1ahgF?usp=drive_link)

## Firmware
UWB wearables have the following features:
* Stream IMU and magnetometer data over USB or BLE, whichever is available.
* IMU: +/- 16g, 16 bits accelerometer, +/-2000dps 16 bits gyroscope, 104Hz sampling rate
* Magnetometer:
* UWB: single sided two way ranging, requires fixed order and number of devices, 40Hz update rate (can be increased reliably to 50Hz)
* Programmable over USB (has bootloader).

## Recording
ROS2 based recording infrastructure. Requires the recording node and mocap PC to be on the same LAN that isn't Eduroam.
Detailed instructions on how to use the recoding setup are available [here](https://docs.google.com/document/d/1CthSUklOoGDMh6isdF5IEQ_eKGQa3VQcj0hrEvuX9m0/edit?tab=t.0#heading=h.n7c9si53meut).
