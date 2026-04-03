## IMU PROCESSING SCRIPT
# - fixes arrival timestamps for each device
# - fills in missing values
# - matches among devices
# - estimates orientation (option to plot to compare)
# - transforms orientation to match gt

################################################################################

import argparse
import csv
import os
from collections import defaultdict
import numpy as np
import polars as pl
from utils.orientation_estimator import OrientationEstimator  # Assuming this is in a separate file


class IMUProcessor:
    def __init__(self, directory, fill_method='nan',plot_quaternions=False, number_of_devices=6, use_synth_mag=False):
        self.directory = directory
        self.input_file = os.path.join(directory, 'imu.csv')
        self.output_file = os.path.join(directory, 'processed_imu.csv')
        self.temp_output_file = os.path.join(directory, 'temp_processed_imu.csv')
        self.sample_rate = 104  # Hz
        self.sample_interval = 1 / self.sample_rate
        self.devices = list(range(number_of_devices))  # Devices 0 to N-1
        self.fill_method = fill_method
        self.last_values = {device: None for device in self.devices}
        self.device_stats = {device: {'initial_samples': 0, 'inserted_samples': 0, 'total_samples': 0, 'intervals': []} for device in self.devices}
        self.plot_quaternions = plot_quaternions
        self.synth_mag = use_synth_mag

    def process_data(self):
        if not os.path.exists(self.input_file):
            print(f"Error: {self.input_file} not found.")
            return

        # Read and sort data by device and timestamp
        device_data = defaultdict(list)
        with open(self.input_file, 'r') as infile:
            reader = csv.reader(infile)
            self.header = next(reader)  # Save the header
            self.header.insert(2, "sequence")  # Add sequence column to header
            for row in reader:
                timestamp, device = float(row[0]), int(float(row[1]))
                if device not in self.devices:
                    continue
                device_data[device].append((timestamp, row))
                self.device_stats[device]['initial_samples'] += 1

        # Process data for each device
        processed_data = []
        for device, data in device_data.items():
            data.sort(key=lambda x: x[0])  # Sort by timestamp
            processed_device_data = self.process_device_data(device, data)
            processed_data.extend(processed_device_data)

        # Sort all processed data by timestamp
        processed_data.sort(key=lambda x: float(x[0]))

        # Second pass: Insert missing samples
        interpolated_data = self.insert_missing_samples(processed_data)

        # Third pass: Group samples from different devices
        self.processed_data, ungrouped_count, inserted_count = self.group_samples(interpolated_data)

        # New step: Remove ungrouped samples at the end
        self.remove_last_group()

        # Write processed data to temporaty output file
        with open(self.temp_output_file, 'w', newline='') as outfile:
            writer = csv.writer(outfile)
            writer.writerow(self.header)
            writer.writerows(self.processed_data)

        print(f"IMU only data saved to {self.temp_output_file}")
        print(f"Number of samples that couldn't be grouped: {ungrouped_count}")
        print(f"Number of samples NaN/placeholder values inserted to complete groups: {inserted_count}")

        self.print_detailed_statistics()

        self.estimate_orientation()


    def process_device_data(self, device, data):
        processed_device_data = []
        expected_timestamp = data[0][0]  # Start with the first timestamp
        prev_timestamp = None

        for i, (current_timestamp, row) in enumerate(data):
            if i == 0:
                # Keep the first timestamp as is
                processed_device_data.append(row)
                self.last_values[device] = row[2:]
                prev_timestamp = current_timestamp
                continue

            time_diff = current_timestamp - expected_timestamp

            if time_diff > self.sample_interval:
                # If there's a significant gap, update the expected timestamp
                num_missing_samples = round(time_diff / self.sample_interval) - 1
                expected_timestamp += num_missing_samples * self.sample_interval

            # Assign the expected timestamp and update for the next sample
            row[0] = f"{expected_timestamp:.9f}"
            processed_device_data.append(row)
            self.last_values[device] = row[2:]
            
            self.device_stats[device]['intervals'].append(expected_timestamp - prev_timestamp)
            prev_timestamp = expected_timestamp
            expected_timestamp += self.sample_interval

        self.device_stats[device]['total_samples'] += len(processed_device_data)
        return processed_device_data
    
    def insert_missing_samples(self, processed_data):
        interpolated_data = []
        for device in self.devices:
            device_data = [row for row in processed_data if int(float(row[1])) == device]
            device_interpolated = []

            for i in range(len(device_data)):
                current_row = device_data[i]
                device_interpolated.append(current_row)

                if i < len(device_data) - 1:
                    current_timestamp = float(current_row[0])
                    next_timestamp = float(device_data[i + 1][0])
                    time_diff = next_timestamp - current_timestamp

                    if time_diff > 1.5 * self.sample_interval:  # Allow for small variations
                        num_missing = round(time_diff / self.sample_interval) - 1
                        for j in range(1, num_missing + 1):
                            missing_timestamp = current_timestamp + j * self.sample_interval
                            if self.fill_method == 'nan':
                                missing_row = [f"{missing_timestamp:.9f}", str(device)] + ['nan'] * (len(current_row) - 2)
                            else:  # fill_method == 'value'
                                missing_row = [f"{missing_timestamp:.9f}", str(device)] + current_row[2:]
                            device_interpolated.append(missing_row)
                            self.device_stats[device]['inserted_samples'] += 1

                # Update last_values after each row
                self.last_values[device] = current_row[2:]

            interpolated_data.extend(device_interpolated)

        # Sort the interpolated data by timestamp
        interpolated_data.sort(key=lambda x: float(x[0]))
        return interpolated_data

    def group_samples(self, interpolated_data):
        grouped_data = []
        current_group = {device: None for device in self.devices}
        ungrouped_count = 0
        inserted_count = 0
        sequence_number = 0
        
        for row in interpolated_data:
            timestamp = float(row[0])
            device = int(float(row[1]))
            if device not in self.devices:
                print("Skipping unknown device", device)
                continue
            
            if current_group[device] is None:
                current_group[device] = row
            else:
                # Check if we have a sample for each device
                # if sum(v is not None for v in current_group.values()) >= self.imus_needed:
                if all(current_group.values()):
                    # Calculate average timestamp for the group
                    avg_timestamp = sum(float(g[0]) for g in current_group.values() if g is not None) / len(self.devices)
                    
                    # Add grouped samples to the result
                    for d in self.devices:
                        if current_group[d] is not None:
                            grouped_row = current_group[d]
                            grouped_row[0] = f"{avg_timestamp:.9f}"
                            grouped_row.insert(2, str(sequence_number))  # Insert sequence number
                            grouped_data.append(grouped_row)
                        else:
                            # Insert a row with NaN or last values for missing devices
                            if self.fill_method == 'nan':
                                inserted_row = [f"{avg_timestamp:.9f}", str(d), str(sequence_number)] + ['nan'] * (len(self.header) - 3)
                            else:  # fill_method == 'value'
                                inserted_row = [f"{avg_timestamp:.9f}", str(d), str(sequence_number)] + self.last_values[d]
                            grouped_data.append(inserted_row)
                            inserted_count += 1
                            self.device_stats[d]['inserted_samples'] += 1
                    
                    # Reset the group and increment sequence number
                    current_group = {d: None for d in self.devices}
                    sequence_number += 1
                else:
                    # If we're replacing a sample before grouping, count it as ungrouped
                    ungrouped_count += 1
                    missing_devices = [d for d, v in current_group.items() if v is None]
                    if missing_devices:
                        print(f"[DEBUG] Incomplete group at timestamp {timestamp:.6f}: missing devices {missing_devices}")
                # Add the current sample to the group
                current_group[device] = row

            # Update last_values
            self.last_values[device] = row[2:]
        
        # Process any remaining samples in the last group
        if any(current_group.values()):
            avg_timestamp = sum(float(g[0]) for g in current_group.values() if g is not None) / len(self.devices)
            for d in self.devices:
                if current_group[d] is not None:
                    grouped_row = current_group[d]
                    grouped_row[0] = f"{avg_timestamp:.9f}"
                    grouped_row.insert(2, str(sequence_number))  # Insert sequence number
                    grouped_data.append(grouped_row)
                    ungrouped_count += 1  # Count these as ungrouped since they don't form a complete group
                else:
                    # Insert a row with NaN or last values for missing devices
                    if self.fill_method == 'nan':
                        inserted_row = [f"{avg_timestamp:.9f}", str(d), str(sequence_number)] + ['nan'] * (len(self.header) - 3)
                    else:  # fill_method == 'value'
                        inserted_row = [f"{avg_timestamp:.9f}", str(d), str(sequence_number)] + self.last_values[d]
                    grouped_data.append(inserted_row)
                    inserted_count += 1
                    self.device_stats[d]['inserted_samples'] += 1
        
        for device in self.devices:
            self.device_stats[device]['total_samples'] = self.device_stats[device]['initial_samples'] + self.device_stats[device]['inserted_samples']
        
        return grouped_data, ungrouped_count, inserted_count
    
    def remove_last_group(self):
        if len(self.processed_data) >= len(self.devices):
            removed_samples = self.processed_data[-len(self.devices):]
            self.processed_data = self.processed_data[:-len(self.devices)]
            print(f"Removed last group of {len(self.devices)} samples.")
            
            # Update device stats
            for row in removed_samples:
                device = int(float(row[1]))
                self.device_stats[device]['total_samples'] -= 1
        else:
            print("Not enough data to remove a full group. No samples removed.")
            
    def print_detailed_statistics(self):
        print("\nDetailed Statistics:")
        
        stats_data = []
        for device in self.devices:
            stats = self.device_stats[device]
            intervals = stats['intervals']
            
            if intervals:
                avg_frequency = 1 / np.mean(intervals)
                min_interval = np.min(intervals)
                max_interval = np.max(intervals)
            else:
                avg_frequency = min_interval = max_interval = 0

            final_intervals = np.diff([float(row[0]) for row in self.processed_data if int(float(row[1])) == device])
            if len(final_intervals) > 0:
                final_avg_frequency = 1 / np.mean(final_intervals)
                final_min_interval = np.min(final_intervals)
                final_max_interval = np.max(final_intervals)
            else:
                final_avg_frequency = final_min_interval = final_max_interval = 0

            stats_data.append({
                "device": device,
                "initial_avg_frequency": avg_frequency,
                "initial_min_interval": min_interval,
                "initial_max_interval": max_interval,
                "initial_samples": stats['initial_samples'],
                "inserted_samples": stats['inserted_samples'],
                "total_samples": stats['total_samples'],
                "final_avg_frequency": final_avg_frequency,
                "final_min_interval": final_min_interval,
                "final_max_interval": final_max_interval
            })

        # Create a DataFrame from the collected statistics
        stats_df = pl.DataFrame(stats_data)

        # Print the DataFrame
        print(stats_df)

        # Optionally, you can also save this DataFrame to a CSV file
        stats_file = os.path.join(self.directory, "imu_processing_statistics.csv")

        # Append statistics instead of overwriting, using file handle for safe appending
        if os.path.exists(stats_file):
            with open(stats_file, 'a') as f:
                stats_df.write_csv(f, include_header=False)
            print(f"Appended statistics to {stats_file}")
        else:
            stats_df.write_csv(stats_file)
            print(f"Created new statistics file {stats_file}")
            
    def estimate_orientation(self):
        print("\nLoading processed data into a Polars DataFrame...")
        df = pl.read_csv(self.temp_output_file)

        # Convert numeric columns to float
        numeric_cols = [c for c in df.columns if c not in ["timestamp", "device", "sequence"]]
        df = df.with_columns([
            pl.col("timestamp").cast(pl.Float64()),
            pl.col("device").cast(pl.Int64()),
            pl.col("sequence").cast(pl.Int64())
        ] + [
            pl.col(c).cast(pl.Float64()).alias(c) for c in numeric_cols
        ])

        
        print("Initializing OrientationEstimator...")
        estimator = OrientationEstimator(df, use_synth_mag=self.synth_mag)
        
        print("Setting estimation method to VQF...")
        estimator.set_estimation_method('vqf')
        
        print("Estimating orientation...")
        estimator.estimate_orientation()
        
        print("Retrieving processed DataFrame with estimated orientations...")
        processed_df = estimator.get_processed_df()
        
        print("Sorting DataFrame by timestamp...")
        processed_df = processed_df.sort("timestamp")
        
        processed_df = processed_df.with_columns(pl.col("device").cast(pl.Int64()))

        print("Saving DataFrame with estimated orientations...")
        processed_df.write_csv(self.output_file)
        print(f"Processed data with orientation estimates saved to {self.output_file}")
        
        if self.plot_quaternions:
            print("Generating quaternion plots...")
            estimator.plot_quaternions(self.directory)
            print(f"Quaternion plots saved in {self.directory}")
            
            print("Generating acceleration plots...")
            estimator.plot_global_acceleration(self.directory) 
            print(f"Acceleration plots saved in {self.directory}")

        else:
            print("Skipping quaternion plot generation")

def main():
    parser = argparse.ArgumentParser(description="Process IMU data, correct timestamps, group samples, and estimate orientation.")
    parser.add_argument("directory", help="Directory containing the imu.csv file")
    parser.add_argument("-f", "--fill", choices=['nan', 'value'], default='value', 
                        help="Method to fill missing data: 'nan' for NaN values, 'value' for last observed values")
    parser.add_argument("-p", "--plot", action="store_true", 
                        help="Generate plots of quaternions")
    parser.add_argument("-n", "--number", type=int,
                        help="Number of IMU devices to process (usually between 6, 12)")
    parser.add_argument("--syn-mag", action="store_true",
                        help="Use synthetic magnetometer data derived from ground-truth orientations")
    args = parser.parse_args()

    assert args.number is not None and args.number > 0, "Please specify the number of IMU devices using -n or --number"
    processor = IMUProcessor(args.directory, fill_method=args.fill, plot_quaternions=args.plot, number_of_devices=args.number, use_synth_mag=args.syn_mag)
    processor.process_data()
    
if __name__ == "__main__":
    main()