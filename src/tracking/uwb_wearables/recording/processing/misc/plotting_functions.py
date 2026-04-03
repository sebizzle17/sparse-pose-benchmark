import matplotlib.pyplot as plt
import polars as pl

def plot_ground_truth(df: pl.DataFrame, device_id: str):
    """
    Plot ground truth position (xyz) and orientation (qx, qy, qz, qw) for a given device ID.
    
    Args:
    df (pl.DataFrame): Dataframe containing the ground truth data
    device_id (str): The ID of the device to plot
    """
    # Filter data for the specific device
    device_data = df.filter(pl.col('device') == device_id)
    
    # Create figure with two subplots stacked vertically
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle(f'Ground Truth Data for Device {device_id}')
    
    # Plot position
    ax1.plot(device_data['timestamp'], device_data['x_gt'], label='X')
    ax1.plot(device_data['timestamp'], device_data['y_gt'], label='Y')
    ax1.plot(device_data['timestamp'], device_data['z_gt'], label='Z')
    ax1.set_xlabel('Timestamp')
    ax1.set_ylabel('Position')
    ax1.legend()
    ax1.set_title('Position (XYZ)')
    
    # Plot orientation
    ax2.plot(device_data['timestamp'], device_data['qx_gt'], label='qX')
    ax2.plot(device_data['timestamp'], device_data['qy_gt'], label='qY')
    ax2.plot(device_data['timestamp'], device_data['qz_gt'], label='qZ')
    ax2.plot(device_data['timestamp'], device_data['qw_gt'], label='qW')
    ax2.set_xlabel('Timestamp')
    ax2.set_ylabel('Orientation (Quaternion)')
    ax2.legend()
    ax2.set_title('Orientation (Quaternion)')
    
    plt.tight_layout()
    plt.show()

def plot_imu_data(df: pl.DataFrame, device_id: str):
    """
    Plot IMU data (acceleration, angular velocity, magnetic field) for a given device ID.
    
    Args:
    df (pl.DataFrame): Dataframe containing the IMU data
    device_id (str): The ID of the device to plot
    """
    # Filter data for the specific device
    device_data = df.filter(pl.col('device') == device_id)
    
    # Create figure with three subplots stacked vertically
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15))
    fig.suptitle(f'IMU Data for Device {device_id}')
    
    # Plot acceleration
    ax1.plot(device_data['timestamp'], device_data['ax'],  '1', label='X')
    ax1.plot(device_data['timestamp'], device_data['ay'],  '1', label='Y')
    ax1.plot(device_data['timestamp'], device_data['az'],  '1', label='Z')
    ax1.set_xlabel('Timestamp')
    ax1.set_ylabel('Acceleration')
    ax1.legend()
    ax1.set_title('Acceleration')
    
    # Plot angular velocity
    ax2.plot(device_data['timestamp'], device_data['gx'],  '1', label='X')
    ax2.plot(device_data['timestamp'], device_data['gy'],  '1', label='Y')
    ax2.plot(device_data['timestamp'], device_data['gz'],  '1', label='Z')
    ax2.set_xlabel('Timestamp')
    ax2.set_ylabel('Angular Velocity')
    ax2.legend()
    ax2.set_title('Angular Velocity')
    
    # Plot magnetic field
    ax3.plot(device_data['timestamp'], device_data['mx'],  '1', label='X')
    ax3.plot(device_data['timestamp'], device_data['my'],  '1', label='Y')
    ax3.plot(device_data['timestamp'], device_data['mz'],  '1', label='Z')
    ax3.set_xlabel('Timestamp')
    ax3.set_ylabel('Magnetic Field')
    ax3.legend()
    ax3.set_title('Magnetic Field')
    
    plt.tight_layout()
    plt.show()

def plot_uwb_data(df: pl.DataFrame, endpoints: str):
    """
    Plot UWB distance and ground truth distance for given endpoints.
    
    Args:
    df (pl.DataFrame): Dataframe containing the UWB data
    endpoints (str): The endpoints to plot
    """
    # Filter data for the specific endpoints
    endpoints_data = df.filter(pl.col('endpoints') == endpoints)
    
    plt.figure(figsize=(12, 6))
    plt.plot(endpoints_data['timestamp'], endpoints_data['distance'], '1',label='UWB Distance')
    
    ret = endpoints_data.get_column('distance_cal', default=None)
    if not (ret is None):
        plt.plot(endpoints_data['timestamp'], endpoints_data['distance_cal'], '1',label='UWB Calibrated')
    plt.plot(endpoints_data['timestamp'], endpoints_data['distance_gt'], '1', label='Ground Truth Distance')
    plt.xlabel('Timestamp')
    plt.ylabel('Distance')
    plt.title(f'UWB Distance vs Ground Truth for Endpoints {endpoints}')
    plt.legend()
    plt.grid(True)
    plt.show()

# Example usage:
if __name__ == "__main__":
    # Load your data
    imu_data = pl.read_csv("imu_sync.csv")
    uwb_data = pl.read_csv("uwb_sync.csv")
    
    # Example calls to plotting functions
    plot_ground_truth(imu_data, "device1")
    plot_imu_data(imu_data, "device1")
    plot_uwb_distance(uwb_data, "device1-device2")