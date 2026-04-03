# Set up the ROS 2 environment
$env:PATH = "C:\dev\ros2_foxy\Scripts;$env:PATH"
$env:PYTHONPATH = "C:\dev\ros2_foxy\Lib\site-packages;$env:PYTHONPATH"

# Source the local setup

.\install\setup.ps1

# Function to start a process and return its ID
function Start-ProcessWithId {
    param (
        [string]$FilePath,
        [string]$ArgumentList
    )
    $pinfo = New-Object System.Diagnostics.ProcessStartInfo
    $pinfo.FileName = $FilePath
    $pinfo.Arguments = $ArgumentList
    $pinfo.UseShellExecute = $false
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo = $pinfo
    $p.Start() | Out-Null
    return $p.Id
}

# Start the main launch file
$mainProcessId = Start-ProcessWithId "cmd.exe" "/c ros2 launch data_parser main_launch.py"

# Wait for the ROS 2 system to initialize
Write-Host "Waiting for ROS 2 system to initialize..."
Start-Sleep -Seconds 1

# Get available COM ports
$comPorts = Get-WmiObject Win32_SerialPort | Select-Object -ExpandProperty DeviceID
Write-Host "Available COM ports:"
$comPorts | ForEach-Object { Write-Host $_ }

# Start serial reader nodes
$serialProcessIds = @()
foreach ($port in $comPorts) {
    Write-Host "Launching serial_reader for $port"
    $processId = Start-ProcessWithId "cmd.exe" "/c ros2 run data_parser serial_reader --ros-args -r __node:=serial_reader_$port -p port:=$port -p baud:=460800" 
    $serialProcessIds += $processId
}

Write-Host "All nodes have been started."
Write-Host "Press Ctrl+C to stop all nodes."

try {
    while ($true) {
        Start-Sleep -Seconds 1
    }
}
finally {
    Write-Host "Stopping all ROS 2 nodes..."
    
    # Stop the main launch file process
    Stop-Process -Id $mainProcessId -Force -ErrorAction SilentlyContinue
    
    # Stop all serial reader processes
    foreach ($id in $serialProcessIds) {
        Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
    }
    
    # Kill any remaining ros2 processes
    Get-Process | Where-Object {$_.Name -like "ros2*"} | Stop-Process -Force
    
    Write-Host "All nodes have been stopped."
}
