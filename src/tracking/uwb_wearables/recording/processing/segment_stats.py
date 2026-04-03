import pandas as pd
import numpy as np
import os
from pathlib import Path
from misc.directory_scanner import scan_inclusive
from scipy.spatial.transform import Rotation as R

def find_parquet_files(root_dir):
    """
    Find all parquet files in the segments subdirectories
    """
    parquet_files = []
    # Get all valid directories using the existing scanner
    valid_dirs = scan_inclusive(root_dir)
    print(f"Scanning {root_dir}")
    
    # Look for parquet files in the segments subdirectory of each valid directory
    for dir_path in valid_dirs:
        segments_dir = os.path.join(dir_path, 'segments')
        if os.path.exists(segments_dir):
            for file in os.listdir(segments_dir):
                if file.endswith('.parquet'):
                    parquet_files.append(os.path.join(segments_dir, file))
    
    print(f"Found {len(parquet_files)} parquet files")
    return parquet_files

def calculate_orientation_stats(root_dir):
    """Calculate orientation error statistics from parquet data"""
    # Find all parquet files
    parquet_files = find_parquet_files(root_dir)
    
    if not parquet_files:
        print("No parquet files found!")
        return

    # Dictionary to store errors per device
    device_errors = {}
    window_errors = {}
    total_samples = {}

    for file_path in parquet_files:
        print(f"Processing {file_path}")
        df = pd.read_parquet(file_path)
        
        # Ensure required columns exist
        required_columns = ['qw_gt', 'qx_gt', 'qy_gt', 'qz_gt', 'qw', 'qx', 'qy', 'qz', 'device', 'timestamp']
        if not all(col in df.columns for col in required_columns):
            print(f"Skipping {file_path} - missing required columns")
            continue
        
        # Convert quaternions to euler angles (in degrees)
        gt_quats = df[['qw_gt', 'qx_gt', 'qy_gt', 'qz_gt']].values
        est_quats = df[['qw', 'qx', 'qy', 'qz']].values
        
        gt_euler = R.from_quat(gt_quats[:, [1,2,3,0]]).as_euler('xyz', degrees=True)
        est_euler = R.from_quat(est_quats[:, [1,2,3,0]]).as_euler('xyz', degrees=True)
        
        # Calculate absolute angular errors
        euler_errors = np.abs(gt_euler - est_euler)

        # Handle wraparound cases (errors > 180 degrees)
        euler_errors = np.minimum(euler_errors, 360 - euler_errors)
        
        # Calculate error statistics per axis
        axis_errors = {
            'x': euler_errors[:, 0],
            'y': euler_errors[:, 1],
            'z': euler_errors[:, 2]
        }
        
        # Calculate mean error across all axes
        mean_errors = np.mean(euler_errors, axis=1)
        
        # Get unique devices
        devices = df['device'].unique()
        
        # Process each device
        for device in devices:
            device_mask = df['device'] == device
            
            # Store per-axis errors
            if device not in device_errors:
                device_errors[device] = {
                    'x': [],
                    'y': [],
                    'z': [],
                    'mean': []
                }
                total_samples[device] = 0
            
            for axis in ['x', 'y', 'z']:
                device_errors[device][axis].extend(axis_errors[axis][device_mask])
            device_errors[device]['mean'].extend(mean_errors[device_mask])
            total_samples[device] += np.sum(device_mask)
                
            # Time window analysis (30-second windows)
            timestamps = df.loc[device_mask, 'timestamp'].values
            if len(timestamps) > 0:  # Check if we have any data for this device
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
    
    # Print detailed statistics for each device
    print("\nPer-Device Orientation Errors (degrees):")
    for device in sorted(device_errors.keys()):
        print(f"\nDevice {device} (Total samples: {total_samples[device]}):")
        for axis in ['x', 'y', 'z', 'mean']:
            errors = np.array(device_errors[device][axis])
            print(f"  {axis.upper()} axis:")
            print(f"    Mean: {np.mean(errors):.2f}°")
            print(f"    Median: {np.median(errors):.2f}°")
            print(f"    Std Dev: {np.std(errors):.2f}°")
            print(f"    95th percentile: {np.percentile(errors, 95):.2f}°")
    
    # Print time-windowed statistics
    print("\nTime-Windowed Orientation Errors (degrees):")
    for device in sorted(window_errors.keys()):
        print(f"\nDevice {device}:")
        for window_start, errors in sorted(window_errors[device].items()):
            window_end = window_start + 30
            avg_error = np.mean(errors)
            std_error = np.std(errors) if len(errors) > 1 else 0
            print(f"  {window_start:3d}-{window_end:3d}s: {avg_error:.2f}° ± {std_error:.2f}°")

if __name__ == "__main__":
    # Example usage
    root_dir = "../rosbags/"
    calculate_orientation_stats(root_dir)