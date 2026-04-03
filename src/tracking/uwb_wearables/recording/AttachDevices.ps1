# Ensure running as administrator
if (-NOT ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole] "Administrator"))  
{  
  Write-Warning "You do not have Administrator rights to run this script!`nPlease re-run this script as an Administrator!"
  Break
}

# Function to check if WSL is running
function Check-WSLRunning {
    $wslStatus = wsl --status
    if ($LASTEXITCODE -ne 0) {
        Write-Host "WSL is not running. Please start WSL and run this script again."
        exit
    }
}

# Check if WSL is running
Check-WSLRunning

# Get all USB devices
$devices = usbipd list

# Function to parse device information
function Parse-DeviceInfo($deviceLine) {
    if ($deviceLine -match '(\d+-\d+)\s+([\da-fA-F]{4}:[\da-fA-F]{4})\s+(.+?)\s+(Not shared|Shared)') {
        return @{
            BusID = $Matches[1]
            VidPid = $Matches[2]
            Description = $Matches[3].Trim()
            State = $Matches[4]
        }
    }
    return $null
}

# Filter devices with VID:PID 1915:521a
$targetDevices = $devices | ForEach-Object {
    $deviceInfo = Parse-DeviceInfo $_
    if ($deviceInfo -and $deviceInfo.VidPid -eq "1915:521a") {
        $deviceInfo
    }
}

if ($targetDevices.Count -eq 0) {
    Write-Host "No devices with VID:PID 1915:521a found."
    exit
}

Write-Host "Target devices found:"
$targetDevices | ForEach-Object { Write-Host "Bus ID: $($_.BusID), Description: $($_.Description), State: $($_.State)" }
Write-Host ""

foreach ($device in $targetDevices) {
    $busId = $device.BusID

    Write-Host "Processing device: $($device.Description)"

    # Only bind if not already shared
    if ($device.State -eq "Not shared") {
        Write-Host "Binding device $busId..."
        usbipd bind --busid $busId
    } else {
        Write-Host "Device $busId is already shared. Skipping bind step."
    }

    # Attach the device to WSL
    Write-Host "Attaching device $busId to WSL..."
    usbipd attach --wsl --busid $busId

    if ($LASTEXITCODE -eq 0) {
        Write-Host "Successfully attached device $busId to WSL."
    } else {
        Write-Host "Failed to attach device $busId to WSL. Error code: $LASTEXITCODE"
    }

    Write-Host ""
}

Write-Host "Script completed. Please check WSL to confirm the devices are attached."


