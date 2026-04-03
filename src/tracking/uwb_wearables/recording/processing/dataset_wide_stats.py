import pandas as pd
import numpy as np
import os
from pathlib import Path
from misc.directory_scanner import scan_inclusive
from scipy.spatial.transform import Rotation as R

def find_csv_files(root_dir, file_name):
    """
    Find all processed_uwb_with_preditctions.csv files in the given directories
    """
    csv_files = []
    # Get all valid directories using the existing scanner
    valid_dirs = scan_inclusive(root_dir)
    print(root_dir)
    
    # Look for our specific CSV file in each valid directory
    for dir_path in valid_dirs:
        csv_path = os.path.join(dir_path,file_name )
        if os.path.exists(csv_path):
            csv_files.append(csv_path)
    
    return csv_files

def calculate_rmse_stats(root_dir):
    # Find all matching CSV files using the directory scanner
    csv_files = find_csv_files(root_dir, 'processed_uwb_with_predictions.csv')
    
    if not csv_files:
        print("No matching CSV files found!")
        return

    # Dictionary to store RMSE values per endpoint
    endpoint_rmses = {}
    file_rmses = []

    # Process each file
    for file_path in csv_files:
        df = pd.read_csv(file_path)
        
        # Get unique endpoints
        endpoints = df['endpoints'].unique()
        
        file_endpoint_rmses = []
        
        # Calculate RMSE for each endpoint in this file
        for endpoint in endpoints:
            endpoint_data = df[df['endpoints'] == endpoint]
            rmse = np.sqrt(np.mean((endpoint_data['distance_filt'] - endpoint_data['distance_gt'])**2))
            
            # Store RMSE for this endpoint
            if endpoint not in endpoint_rmses:
                endpoint_rmses[endpoint] = []
            endpoint_rmses[endpoint].append(rmse)
            file_endpoint_rmses.append(rmse)
        
        # Calculate average RMSE across all endpoints in this file
        file_avg_rmse = np.mean(file_endpoint_rmses)
        file_rmses.append(file_avg_rmse)
        print(f"\nFile: {file_path}")
        print(f"Average RMSE across all endpoints: {file_avg_rmse:.4f}")

     # Print overall statistics
    print("\n=== Overall Statistics ===")
    
    # Print average RMSE and std dev for each endpoint across all files
    print("\nPer-Endpoint Statistics:")
    for endpoint, rmses in endpoint_rmses.items():
        avg_rmse = np.mean(rmses)
        std_rmse = np.std(rmses)
        print(f"Endpoint {endpoint}:")
        print(f"  Average RMSE: {avg_rmse:.4f}")
        print(f"  Std Dev RMSE: {std_rmse:.4f}")
    
    # Calculate and print global statistics
    global_avg_rmse = np.mean([rmse for rmses in endpoint_rmses.values() for rmse in rmses])
    global_std_rmse = np.std([rmse for rmses in endpoint_rmses.values() for rmse in rmses])
    print(f"\nGlobal Statistics (across all endpoints and files):")
    print(f"  Average RMSE: {global_avg_rmse:.4f}")
    print(f"  Std Dev RMSE: {global_std_rmse:.4f}")
    
    # Print average RMSE across files
    avg_file_rmse = np.mean(file_rmses)
    std_file_rmse = np.std(file_rmses)
    print(f"\nFile Statistics (based on file averages):")
    print(f"  Average RMSE: {avg_file_rmse:.4f}")
    print(f"  Std Dev RMSE: {std_file_rmse:.4f}")

def calculate_orientation_stats(root_dir):
    """Calculate orientation error statistics from IMU data"""
    # Find all matching CSV files
    csv_files = find_csv_files(root_dir, 'processed_imu.csv')
    
    if not csv_files:
        print("No matching IMU CSV files found!")
        return

    # Dictionary to store errors per device
    device_errors = {}
    window_errors = {}

    for file_path in csv_files:
        df = pd.read_csv(file_path)
        
        # Convert quaternions to euler angles (in degrees)
        gt_quats = df[['qw_gt', 'qx_gt', 'qy_gt', 'qz_gt']].values
        est_quats = df[['qw', 'qx', 'qy', 'qz']].values
        
        gt_euler = R.from_quat(gt_quats[:, [1,2,3,0]]).as_euler('xyz', degrees=True)
        est_euler = R.from_quat(est_quats[:, [1,2,3,0]]).as_euler('xyz', degrees=True)
        
        # Calculate absolute angular errors
        euler_errors = np.abs(gt_euler - est_euler)

        # Handle wraparound cases (errors > 180 degrees)
        euler_errors = np.minimum(euler_errors, 360 - euler_errors)
        
        # Calculate mean error across all axes
        mean_errors = np.mean(euler_errors, axis=1)
        
        # Get unique devices
        devices = df['device'].unique()
        # Process each device
        for device in devices:
            device_mask = df['device'] == device
            device_errors.setdefault(device, []).extend(mean_errors[device_mask])
                
            # Time window analysis (30-second windows)
            timestamps = df.loc[device_mask, 'timestamp'].values
            start_time = timestamps.min()
                
            for window_start in range(0, int((timestamps.max() - start_time) + 1), 30):
                window_end = window_start + 30
                window_mask = (timestamps >= (start_time + window_start)) & \
                            (timestamps < (start_time + window_end))
                    
                if not window_mask.any():
                    continue
                        
                window_error = np.mean(mean_errors[device_mask][window_mask])
                window_errors.setdefault(device, {}).setdefault(window_start, []).append(window_error)
    
    print("\n=== Orientation Error Statistics ===")
    
    # Print average error for each device
    print("\nPer-Device Average Orientation Error (degrees):")
    for device, errors in device_errors.items():
        avg_error = np.mean(errors)
        print(f"Device {device}: {avg_error:.2f}°")
    
    # Print time-windowed statistics
    print("\nTime-Windowed Orientation Errors (degrees):")
    for device in window_errors:
        print(f"\nDevice {device}:")
        for window_start, errors in sorted(window_errors[device].items()):
            window_end = window_start + 30
            avg_error = np.mean(errors)
            print(f"  {window_start}-{window_end}s: {avg_error:.2f}°")

if __name__ == "__main__":
    # Example usage
    root_dir = "../rosbags/"
    calculate_rmse_stats(root_dir)
    # calculate_orientation_stats(root_dir)