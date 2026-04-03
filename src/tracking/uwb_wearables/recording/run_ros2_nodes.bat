@REM @echo off
@REM setlocal enabledelayedexpansion

@REM :: Set up the ROS 2 environment
@REM call C:\dev\ros2_foxy\local_setup.bat

@REM :: Create a temporary file to store process IDs
@REM set "pid_file=%TEMP%\ros2_pids.txt"
@REM if exist "%pid_file%" del "%pid_file%"

@REM :: Launch the main launch file in a new window
@REM start "ROS2 Launch File" cmd /c "ros2 launch data_parser main_launch.py & pause"

@REM :: Wait for the ROS 2 system to initialize
@REM echo Waiting for ROS 2 system to initialize...
@REM timeout /t 10 > nul

@REM :: Get a list of available COM ports using PowerShell
@REM echo Available COM ports:
@REM for /f "usebackq tokens=1" %%G in (`powershell -command "Get-WmiObject Win32_SerialPort | Select-Object -ExpandProperty DeviceID"`) do (
@REM     echo %%G
@REM )

@REM echo.
@REM echo Launching serial_reader nodes:
@REM for /f "usebackq tokens=1" %%G in (`powershell -command "Get-WmiObject Win32_SerialPort | Select-Object -ExpandProperty DeviceID"`) do (
@REM     echo Launching serial_reader for %%G
@REM     start "Serial Reader %%G" cmd /c "echo Starting serial_reader for %%G & ros2 run data_parser serial_reader --ros-args -r __node:=serial_reader_%%G -p port:=%%G -p baud:=460800 & echo Serial reader for %%G has stopped & pause"
@REM )

@REM echo All nodes have been started.
@REM echo The main launch file and each serial reader are running in separate windows.
@REM echo Close this window to attempt to stop all nodes.

@REM :: Wait for this window to be closed
@REM pause > nul

@REM :cleanup
@REM echo.
@REM echo Stopping all ROS 2 nodes...

@REM :: Kill all windows with titles starting with "ROS2" or "Serial Reader"
@REM taskkill /F /FI "WINDOWTITLE eq ROS2*" 2>nul
@REM taskkill /F /FI "WINDOWTITLE eq Serial Reader*" 2>nul

@REM :: Kill any remaining ros2 processes
@REM taskkill /F /IM ros2.exe 2>nul

@REM echo All nodes have been stopped.
@REM exit /b
powershell -ExecutionPolicy Bypass -File "%~dp0run_ros2_nodes.ps1"