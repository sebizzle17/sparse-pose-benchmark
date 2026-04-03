# SIPLAB UWB-IMU sensor nodes data recording

Data recording software for our IMU-UWB sensor nodes. It's built in ROS2 (foxy) and records: IMU data, UWB data, and ground truth data from Optitrack.

## What the recording sofware does

* Records raw IMU, UWB and stats from each sensor connected to the receivers via BLE. This is handled in the  `serial_reader` node of the `data_parser` package
* Records raw Optitrack data for all configured rigid bodies. This is handled in the  `mocap_optitrack_client` node of the `ros2-mocap_optitrack` package
* Spawns a command-line interface to send commands to the sensors
    * `s` : start streaming, all sensors will stream data
    * `q` : pause streaming, sensors will stop streaming data but won't turn off
    * `d` : disable UWB, stops UWB ranging to save power (important to do before charging)
    * `e` : enable UWB, re-start UWB ranging (also useful if it is hanging)
    * This is handled in the  `user_input` node of the `data_parser` package
* Opens a GUI panel to show the status of each connected device. This is handled in the  `monitor` node of the `data_parser` package.
> The device with the largest ID will not have a UWB data stream, by design
* Synchronises UWB and IMU streams
* Data is recorded as a `rosbag`for the session. The rosbag can be replayed, or processed with the tools in the `./processing` folder to extract data as csv.

## Sensors setup
* Plug receiver boxes to the recording PC: the power LED should be on (Green), the blue LED should be blinking (waiting for BLE devices)

* Place the sensors on a person
Two person setup (2x6):

|Sensor ID | Placement |
|:---:|:---:|
|0, 6 | pelvis|
|1, 7 | left hand|
|2, 8 | right hand|
|3, 9 | head |
|4, 10| left leg|
|5, 11| right leg|

One person with 10 sensors (The arrows are when the person stands in N-pose)

|Sensor ID | Placement |
|:---:|:---:|
|0 | pelvis, arrow up|
|1 | left hand, arrow down|
|2 | right hand, arrow down|
|3 | head, arrow up |
|4 | left leg under knee, arrow up|
|5 | right leg under knee, arrow up|
|6 | left upper arm, arrow down|
|7 | right upper arm, arrow down|
|8 | left upper leg, arrow up|
|9 | right upper leg, arrow up|


* Turn on the sensors using the switch
* Make sure all sensors are connected to BLE : blue LED stops blinking and stays on on both devices and the receiver box.

* Optional : attach the Optitrack rigid bodies markers on the devices if recording ground truth. Make sure the orientation is consistent: arrow in the direction of the UWB/BLE antenna / away from USB-C port

* When all the devices are connected and ready, you can start the recording software.
* IMPORTANT: The recorded person has to be in the OptiTrack frame when starting the recording! (Otherwise processing has issues)
* Additionally: We recommend starting in T-pose when pressing the recording software. Then the processing under /recording/processing/utils/orientation_estimator.py, _process_group() works, you can just use _transform_inputs. Note that you have to potentially change them, such that the sensors that are facing the same way get the same transformation. 

* When recording is done, detach the sensors from the person and record a calibration take (just to be sure)
* The calibration take should be done after each session/day, and it consists of placing all the sensors in one corner of the recording area, moving each sensors after each other to the other diagonal of the room (slow, consistent, and with direct line-of-sight to the other sensors!), and coming back again. Do this for every sensor. 

* Before turning off the devices, use the recording software to send a `d` command: this will disable UWB ranging, so you can charge the devices faster.

* Charge the devices using a USB-C charger: make sure the devices are TURNED ON when charging. You will know a device is charging when a yellow LED turns on next to the power switch. When charging is done, the LED will turn off. You can then turn off the devices, unplug them, and store them in their box.

## Troubles
If you have troubles, ask Rayan, Ying or Sebastian.

Common issues
* When starting a new project, make sure you know your sensor firmware. In Dec. 2025, the firmware was configured to be working with up to 12 sensors at a time. If anything changes, you need to flash each device with the new firmware. Its simpler than it sounds.
* Start recording when in OptiTrack frame
* The white dashboard that lists every sensor is not reliable. If the sensor is listed, its not guaranteed that everything is working. But if the sensor is not listed, it is not recorded.
* Before every recording, make sure to have as many blue lights on the yellow receiver boxes as you have sensors. If not, plug out and plug it in again. If still nothing, open the receiver box, and press the bower buttons of the USB hubs for receivers that have no LED. If still nothing, check that the sensor is actually on.
* In the white popup dashboard you can see, if you are getting Mocap data. This only works on the same device, so when you are on the desktop that is directly connected to OptiTrack.
* If you are streaming the OptiTrack to another device (e.g. Ubuntu Laptop), make sure to test your WiFi! eduroam potentially does not work, and our phone hotstop seemed to work but later revealed laggy OptiTrack data. Use a dedicated WiFi router if possible. Or even easier: Use the recording PC itself.
* If there is no "OK" in the dashboard under Mocap, make sure 
    * the OptiTrack Motive software is even recording
    * has the right IP set under the "Streaming plane"
    * the recording software was build with the correct natconfig.yaml IP set (Windows: get with `ipconfig`, copy the IPv4 address)
    * the rigid bodies in the Motive software have the right "Streaming ID" in der Properties set (Sensor 0 = ID 1, Sensor 1 = ID 2, etc.); especially if you added a rigid body or modified any

* Maybe you find your issue solved by following the Checklist

## Motive setup
In the Streaming pane in motive do the following:

* Turn on Broadcating Frame Data
* Choose the correct Local Interface:
    * recording on a separate linux PC: choose the IP of the Wifi interface (or ethernet, if you connect the two PCs over ethernet). Make sure the Windows PC and Linux PC are on the same LAN.
    * recording on Windows (native) : choose any of the available interfaces
    * recordign on Windows (dev container) : TBD
* Edit the  `server_address` parameter in the [natnet client configuration](./src/ros2-mocap_optitrack/mocap_optitrack_client/config/natnetclient.yaml) to match the IP you selected.
* Make sure Rigid Bodies is toggled on
* Select Up Axis: Z Up
* Select transmission type as Multicast
* Turn off other streaming engines (ex: VRPN, Trackd)

> Note: if you choose to stream over Wifi, do not use `eduroam` or `eth` networks, because they will block streaming. Use another wifi network, such as a phone hotspot or a separate LAN.

## How to run

### Linux and containers

```bash
cd <path>/rosnodes

# build
colcon build

# source the new build
source install/setup.bash

# start
ros2 launch data_parser main_launch.py
```

### Windows (native)
In a  `x64 native Tools Command Prompt for VS 2019` window
```bash
cd <path>\rosnodes

# source ROS environment
all C:\dev\ros2_foxy\setup.bat

# build
colcon build --symlink-install

# source the local environment
call install\setup.bat

# call the script to launch the nodes
.\run_ros2_nodes.bat
```

## Installation
### Linux - dev container
This is the preferred way of running the recording software

* Follow [this tutorial](https://code.visualstudio.com/docs/devcontainers/tutorial) on how to use dev containers in VS Code: you'll need to install VS Code and Docker.

* Once installed, open this repository in VS Code and Open it in a container: this will build a docker image with all the required dependencies.

* After the container builds successfully, you'll need to build the ros packages. In `home\ws`

```bash
cd home/ws
colcon build
```

* Then source the new build
```bash
source install/setup.bash
```

* Finally run the recording software
```bash
ros2 launch data_parser main_launch.py
```

* Recorded rosbags will be in a new diractory: `./rosbags`
* Use the processing scripts to extract data as csv files: detailed instructions [here](./processing/README.md)

> You might have issues building depending on which/how many USB devices you have connected. To avoid that, make sure you plug in the receivers BEFORE building the container. Comment out the serial ports you are not using in the `.devcontainer/devcontainer.json` file.You might need to rebuild the container if you disconnect or reset a device. Hopefully I find a workaround for this.


### Ubuntu - native
If you don't want to use a Docker container to record, you'll need:
* Use Ubunutu 20.04 as your OS
* Install ROS2 Foxy, by following [these instructions](https://docs.ros.org/en/foxy/Installation/Ubuntu-Install-Debians.html).
* Make sure you have `colcon` installed to build the packages: [follow these instructions](https://docs.ros.org/en/foxy/Tutorials/Beginner-Client-Libraries/Colcon-Tutorial.html)
* Install other python dependencies:
```bash
pip3 install pyserial pandas numpy scikit-learn scipy pyyaml polars rosbags tqdm matplotlib
```
* `cd` to your worspace and source your ros2 environment and build the packages
```bash
cd <your-path>/rosnodes/
source <your ros2 foxy installation>
colcon build
```
* Then source the new build
```bash
source install/setup.bash
```

* Finally run the recording software
```bash
ros2 launch data_parser main_launch.py
```

* Recorded rosbags will be in a new diractory: `./rosbags`
* Use the processing scripts to extract data as csv files: detailed instructions [here](./processing/README.md)

### Windows 10 - native
This is painful to install but useful if you want to record on the same machine that is running Motive

* Follow instructions to install [ROS2 Foxy on Windows](https://docs.ros.org/en/foxy/Installation/Windows-Install-Binary.html). I did not need to install debug mode. However, I strongly recommend you remove any existing Python installation and install pytho3.8 as the instructions require.
> note: one of the steps asks you to install OpenSSL 1.1.1 but the page doesn't list it: use choco to install it ```choco install openssl --version=1.1.1```

* Install `colcon` build tools as instructed [here](https://docs.ros.org/en/foxy/Tutorials/Beginner-Client-Libraries/Colcon-Tutorial.html#install-colcon)

Building on windows is a little ivolved:

* Make sure you enable Long Paths: [like this](https://www.microfocus.com/documentation/filr/filr-4/filr-desktop/t47bx2ogpfz7.html)

* Make sure python, and the other things you've installed are on your PATH

* Install additional python dependencies
```bash
pip install pyserial pandas numpy scikit-learn scipy pyyaml polars rosbags tqdm matplotlib
```
* Enable developed mode your windows settings: Settings > Update & Security > For developers > enable Developer Mode

* Make sure you enabled the C++ Desktop development options in Visual Studio as the ROS2 installation mentions: the default check marks on the right column work fine.

* You can only build inside a Visual Studio environment: open the project in Visual Studio 2019.
> Even with the long file extention, Windows doesn't like very long file names. I recommend cloning the project in a short path. I cloned it in the same folder as the foxy installation: `C:\dev`

* The `ros2_mocap_optitrack` package needs to be slightly modified to work on windows:
in `MoCapPublisher.cpp`:

```C++
#include <unistd.h> teh// comment this line out
#include <Windows.h> // add this line
```

* Building requires a Visual Studio 2019 environment: you can open Visual Studio directly or use a developer command prompt by searching for `x64 native Tools Command Prompt for VS 2019`. Source the ros2 environment and build the project.
> Note: you need VS2019, 2022 is not compatible. But it's not easy to get anymore. [This link](https://web.archive.org/web/20211009045628/https://download.visualstudio.microsoft.com/download/pr/1051e775-b2c9-4b7a-a227-1e60bffe102a/c758f79e86d619d6d1998fd67820f4970d803c28f447f503acc183df003719ec/vs_Community.exe) and [this one](https://www.techspot.com/downloads/7241-visual-studio-2019.html) have worked for me, alternatively, check out [this stack overflow post](https://stackoverflow.com/questions/63297596/is-there-a-way-to-download-a-specific-version-of-visual-studio-2019)

```bash
call C:\dev\ros2_foxy\setup.bat
colcon build --symlink-install
```
> Note: I had issues using the `--merge-install` option the colcon manual recommends on Windows. Use the option `--cmake-clean-cache` if you're switching between builds with different options, to clean things up. If it still complains, delete the install, log and build folders before rebuilding.

* The build might have a bunch of warnings that don't appear when building on linux, but that's fine.

* Starting the recording software is also not straight forward: there is an [issue]() when starting nodes that need to access the serial ports from a launch file, so I've make a batch script to handle the launch. This script will call another powershell script that calls the nodes... (I know, terrible)
```bash
cd <path>\rosnodes
# source the ros2 env
call C:\dev\ros2_foxy\setup.bat

# source the local
call install\setup.bat

# call the script to launch the nodes
.\run_ros2_nodes.bat
```
> Note: `ctrl+c` will quit the nodes (give it some time) but won't close the windows for the user input and monitor. You'll have to do that manually yourself.

### Windows - dev container
Here we run our linux dev container on the Windows machine.

* [Follow the steps](https://code.visualstudio.com/docs/devcontainers/tutorial) to enable Dev Container developement with VS Code: this includes installing the VS code extentions as well as Docker Desktop.
> Note: install the latest version of Docker Desktop (v4.34.1 or newer) as it has supprt for Host Network mode.

* Open Docker Desktop and login with your personal account (no need for enterprise account). In Settings > General, make sure the `Use WSL 2 based engine` check-mark is ticked. In Settings > Resources > Advanced > Network, make sure the `Enable host networking` is enabled.

* Opening the dev container in Windows requires a few different steps: in the `./devcontainer/devcontainer.json` file, comment out the linux portion and uncomment the windows one.

* You need to install an Xserver to enable the command and monitoring windows: for that install [VcXsrv](https://sourceforge.net/projects/vcxsrv/).
* Make sure you turn on / launch the Xserver (just click on the shortcut and then "Next" until the end)

* Because there is some degree of virtualization when running Docker on Windows, we need extra steps to access USB devices.
    * Follow [these steps](https://learn.microsoft.com/en-us/windows/wsl/connect-usb) to install `usbipd-win`.
    * Plug in the receiver block and run the `AttachDevices.ps1` powershell script AS ADMINISTRATOR. This will find and expose USB devices that match the receiver profile so that Docker can find them

* Now you can build the container

* After the container builds successfully, you'll need to build the ros packages. In `home\ws`

```bash
cd home/ws
colcon build
```

* Then source the new build
```bash
source install/setup.bash
```

* Finally run the recording software
```bash
ros2 launch data_parser main_launch.py
```
> NOTE: At the moment ground truth data recording doesn't work : need to find a way for it to work


## Known issues

**Devcontainer on Windows**
If you figure out how to do networking between Host and container on Docker for Windows let me know. It would make everyone's lives easier.

**Serial port from Launch file on Windows**
If you figure out how to launch the serial node on Windows through the launch file, let me know. It would make the process partially eaiser.

## Checklist
This is the checklist of Sebastian Hubold, done before every recording, maybe it helps you out.

Quick access links:
OptiTrack:  Quick Start Guide: Getting Started | EXTERNAL OptiTrack Documentation 
Xsens manual: https://www.movella.com/hubfs/Downloads/Manuals/MVN_User_Manual.pdf
Xsens tutorials: Video Tutorials
Xsens motioncloud: Xsens - MotionCloud
1h+ Before the recording session
Charge the custom/Xsens sensors

Session preparation (20 min)
Check camera SD cards
Set up PCs
WiFi: eduroam (this works only when Motive+uwb are on same PC)
Computer 1: Motive + uwb wearables code
Computer 2: Xsens software
Calibrate Optitrack 
Check camera color (all staying blue) and all 20 cameras in Motive visible
wand all capture area.  
+ Calibration checkerboard for cameras underneath
rigid body trackers are all recognised.
Assets pane -> Remove other rigid body
Check that rigid bodies are aligned with sensors

Make sure custom sensors and Optitrack are on the same network: eduroam
Check IP on terminal:  ipconfig
Open the Streaming pane in Motive:  select the same Wifi interface IP. 
Open the file at C:\dev\Ultraweirdband\rosnodes\src\ros2-mocap_optitrack\mocap_optitrack_client\config\natnetclient.yaml and check that the server_address parameter matches the IP address you selected in motive. If it doesn’t, change it and rebuild the package

Need to rebuild if IP changed: 	
Make sure no other instance of the recording software is running
Open an x64 native Tools Command Prompt for VS 2019. 
Type the following commands to setup the environment and build the code


> cd C:\dev\Ultraweirdband\rosnodes
> call C:\dev\ros2_foxy\setup.bat
> colcon build --symlink-install
> call install\setup.bat
Some warnings will show up but you know it worked when you see the line “ 4 packages finished”

Sensors
plug in receiver sets
all the boards in the receiver set turn on and the blue LEDs are blinking

Xsens
sensors are blinking
stop charging and plug in receivers
PC recognize set successfully (if not, select other systems and try again)

Participant preparation:
Sign the participation agreement
Add the body measurements on the participation form
Explain the study quickly
Go through the movements with the participant

Cameras:
Put go pros on the correct tripods
4k setting
Enable tripod mode
Enable view wide
Disable motion stabilization / hypersmooth
When participants arrive (1h)
Tell participants: 
bathroom
careful of Optitrack

Xsens
Measure them, note it in the software and write it down
put on straps
put on sensors
Walk around for 10 secs before the calibration

XSens Calibration
Make sure straps are tight enough (especially thighs)
Wrists, lower legs, pelvis are inside the band
Feets parallel
Standing upright
Both arms and legs are straight line down
Orientation during calibration: The same direction as Optitrack triangle along the long side
Check calibration by lifting arms, lifting legs, moving head, going down, rotating feet


Recording (1h)
Turn on custom sensors
check all connected: all the blue LEDs of the receiver sets are  solid blue (no longer blinking) 
-> if a device is not connected try disconnecting and reconnecting the receiver set.
 
On two x64 windows to setup the environment:
cd C:\dev\Ultraweirdband\rosnodes

On one x64, start the recording software 
run_ros2_nodes.bat

It will spawn a Sensor Command window and a Monitor window.
The software opens 12 serial ports
-> COM1 port will always fail, it’s usually another USB device that isn’t one of our devices


on the other x64, check that you are getting Optitrack data:
ros2 topic echo mocap_rigid_bodies
Check that the the mocap topic didn’t crash


IMPORTANT: Only start recording when the subject is in the optitrack range! (also if you are doing a solo-recording)
(If not done, the preprocessing pipeline fails due to NaN in GT, which leads to zero-norm quaternions. An untested fix could be removing the first lines of the recording until you are in frame.)

Recording starts
Tell participants: 
Teach them to do a proper T pose, and 123 jump
Participant claps
10s later, you clap
always stay in the capture area, including hands!
make sure sensors are placed tightly
can stop any time if anything goes wrong: sensor loose


give instruction every 30 seconds
free to talk, and move 
rest any time

In the run_ros2_nodes.bat window

send “e” to enable UWB
 
Make sure Ctrl+C to stop x64 after each recording
run_ros2_nodes.bat
start Xsens recording 
T pose
send “s” to start streaming
check that all the devices appear on the Monitor window

jump, T pose for 3 seconds, Clap above head
Start the timer

Recording ends
stand where started
Instructor Clap
Jump
T pose for 3 seconds
Participant Clap 
send “q” to stop streaming
stop XSens recording
Make sure Ctrl+C to stop x64 after each recording

After the last recording
UWB calibration recording
Ask participants stay in the capture area
Remove the custom sensors and place them on the floor,  do not turn them off yet,
Start a new recording
send “s” to start streaming
sensors on the floor and move them one at a time as close and far as possible inside the capture area, slowly, for about 60s each.
send “q” to stop streaming 
send “d” to disable UWB for faster charging
close all recording terminals and software

Before leaving
Recalibrate Xsens recording

Charge sensors
Charge Cameras
Charge Xsens

Process Rosbags recordings
Download preprocessed folders
Export and Download Xsens recordings 

Remove and turn off sensors from charging


