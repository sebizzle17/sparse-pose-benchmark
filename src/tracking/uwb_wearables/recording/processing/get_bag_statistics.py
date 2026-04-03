import polars as pl 
from misc.plotting_functions import plot_ground_truth, plot_imu_data, plot_uwb_data
import os
import argparse

def summarize_data(imu_data: pl.DataFrame, uwb_data: pl.DataFrame, rosbag_path: str):
    summary = []

    # 1. Duration of IMU data
    imu_duration = imu_data['timestamp'].max() - imu_data['timestamp'].min()
    summary.append(f"1. IMU data duration: {imu_duration:.2f} seconds")

    # 2. Duration of UWB data
    uwb_duration = uwb_data['timestamp'].max() - uwb_data['timestamp'].min()
    summary.append(f"2. UWB data duration: {uwb_duration:.2f} seconds")

    # 3. Check if ground truth data is available
    has_gt = not imu_data['x_gt'].is_nan().all()
    summary.append(f"3. Ground truth data available: {'Yes' if has_gt else 'No'}")

    # 4. Unique devices and endpoints
    devices = imu_data['device'].unique().to_list()
    endpoints = uwb_data['endpoints'].unique().to_list()
 
    # 5. Average frequencies for each device
    summary.append(f"4. IMU data frequency:")
    for dev in devices:
        dev_data = imu_data.filter(pl.col('device') == dev)
        imu_freq = len(dev_data) / imu_duration
        summary.append(f"{dev}: {imu_freq:.2f} Hz")

    # 6. Average frequencies for each endpoint
    summary.append("5. UWB data frequency:")
    for ep in endpoints:
        ep_data = uwb_data.filter(pl.col('endpoints') == ep)
        uwb_freq = len(ep_data) / uwb_duration
        summary.append(f"{ep}: {uwb_freq:.2f} Hz")

    # Save summary to file
    summary_path = os.path.join(rosbag_path, "summary.txt")
    with open(summary_path, 'w') as f:
        f.write('\n'.join(summary))

    print("Summary saved to:", summary_path)
    print('\n'.join(summary))  # Also print to console

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Process and analyze rosbag data.")
    parser.add_argument("rosbag_path", help="Path to the directory containing the rosbag CSV files")
    parser.add_argument("-f", "--final", action="store_true", help= "view the processed files")
    parser.add_argument("-p", "--plot", action="store_true", help="Enable plotting")
    args = parser.parse_args()

    # Ensure the provided path exists
    if not os.path.isdir(args.rosbag_path):
        print(f"Error: The directory {args.rosbag_path} does not exist.")
        return

    # Construct file paths
    if args.final: 
        imu_csv_path = os.path.join(args.rosbag_path, "processed_imu.csv")
        uwb_csv_path = os.path.join(args.rosbag_path, "processed_uwb.csv")
    else:
        imu_csv_path = os.path.join(args.rosbag_path, "imu.csv")
        uwb_csv_path = os.path.join(args.rosbag_path, "uwb.csv")

    # Check if the required CSV files exist
    if not os.path.isfile(imu_csv_path) or not os.path.isfile(uwb_csv_path):
        print(f"Error: Required CSV files not found in {args.rosbag_path}")
        return

    # Load data
    imu_data = pl.read_csv(imu_csv_path)
    uwb_data = pl.read_csv(uwb_csv_path)

    # Generate and save summary
    summarize_data(imu_data, uwb_data, args.rosbag_path)

    if args.plot:
        # Plot ground truth and IMU data for each device
        devices = imu_data['device'].unique()
        print("Devices:", devices)
        for dev in devices:
            # plot_ground_truth(imu_data, dev)
            plot_imu_data(imu_data, dev)

        # Plot UWB data for each endpoint
        endpoints = uwb_data['endpoints'].unique()
        print("Endpoints:", endpoints)
        for ep in endpoints:
            plot_uwb_data(uwb_data, ep)
    else:
        print("Plotting disabled. Use -p or --plot option to enable plotting.")

if __name__ == "__main__":
    main()