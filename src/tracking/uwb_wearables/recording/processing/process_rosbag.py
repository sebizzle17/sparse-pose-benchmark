import argparse
import os
from utils.process_imu import IMUProcessor
from utils.process_uwb import UWBProcessor
from utils.sync_imu_uwb import IMUUWBSynchronizer
from misc.file_management import extract_date_from_directory, get_calibration_file
def main():
    parser = argparse.ArgumentParser(description="Process IMU and UWB data from a rosbag, and synchronize them.")
    parser.add_argument("directory", help="Directory containing the input files")
    
    # IMU processing options
    parser.add_argument("--imu-fill", choices=['nan', 'value'], default='value',
                        help="Method to fill missing IMU data: 'nan' for NaN values, 'value' for last observed values")
    parser.add_argument("--imu-plot", action="store_true", help="Generate plots of estimated quaternions and global acceleration ")
    parser.add_argument("-n", "--sensors", type=int, help="Number of sensors")

    # UWB processing options
    parser.add_argument("--uwb-fill", choices=['nan', 'value'], default='value',
                        help="Method to fill missing UWB data: 'nan' for NaN values, 'value' for last observed values")
    parser.add_argument("--uwb-plot", action="store_true", help="Generate a plot of UWB data")
    parser.add_argument("--calibration", default="date", 
                        help="Calibration mode: 'date' to use calibration file with matching date, or specify a filename for a specific calibration file")

    args = parser.parse_args()

    # Process IMU data
    print("Processing IMU data...")
    imu_processor = IMUProcessor(args.directory, fill_method=args.imu_fill, plot_quaternions=args.imu_plot, number_of_devices=args.sensors)
    imu_processor.process_data()

    # Process UWB data
    print("\nProcessing UWB data...")
    if args.calibration == "date":
        calibration_file = get_calibration_file(args.directory)
        if calibration_file is None:
            raise ValueError("Could not find a matching calibration file. Please specify a calibration file.")
        uwb_processor = UWBProcessor(args.directory, fill_method=args.uwb_fill, calibration_file=calibration_file)
    else:
        uwb_processor = UWBProcessor(args.directory, fill_method=args.uwb_fill, calibration_file=args.calibration)
    uwb_processor.run(plot=args.uwb_plot)

    # Synchronize IMU and UWB data
    print("\nSynchronizing IMU and UWB data...")
    synchronizer = IMUUWBSynchronizer(args.directory)
    synchronizer.run()

    print("\nAll processing complete.")

if __name__ == "__main__":
    main()