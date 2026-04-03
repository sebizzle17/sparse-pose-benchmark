import pandas as pd
import numpy as np
import argparse
import os

class IMUUWBSynchronizer:
    def __init__(self, input_dir):
        self.input_dir = input_dir
        self.uwb_file = os.path.join(input_dir, "processed_uwb.csv")
        self.imu_file = os.path.join(input_dir, "processed_imu.csv")
        self.summary_file = os.path.join(input_dir, "imu_uwb_sequence_matching.csv")
        self.uwb_df = None
        self.imu_df = None
        self.summary_df = None

    def read_data(self):
        print("Reading UWB data...")
        self.uwb_df = pd.read_csv(self.uwb_file)
        print("Reading IMU data...")
        self.imu_df = pd.read_csv(self.imu_file)

        # Convert timestamp columns to float for comparison
        self.uwb_df['timestamp'] = self.uwb_df['timestamp'].astype(float)
        self.imu_df['timestamp'] = self.imu_df['timestamp'].astype(float)

    def synchronize(self):
        print("Sorting dataframes...")
        # Sort both dataframes by timestamp
        self.uwb_df = self.uwb_df.sort_values('timestamp')
        self.imu_df = self.imu_df.sort_values('timestamp')

        print("Finding closest IMU timestamps...")
        # Find the index of the closest IMU timestamp for each UWB timestamp
        closest_indices = np.searchsorted(self.imu_df['timestamp'], self.uwb_df['timestamp'], side='right') - 1
        
        # Ensure indices are within bounds
        closest_indices = np.clip(closest_indices, 0, len(self.imu_df) - 1)

        print("Creating summary dataframe...")
        # Create the summary dataframe
        self.summary_df = pd.DataFrame({
            'uwb_sequence': self.uwb_df['sequence'],
            'imu_sequence': self.imu_df['sequence'].iloc[closest_indices].values,
            'uwb_timestamp': self.uwb_df['timestamp'],
            'imu_timestamp': self.imu_df['timestamp'].iloc[closest_indices].values
        })

        print("Removing duplicates...")
        # Remove duplicates, keeping the pair with the smallest time difference
        self.summary_df['time_diff'] = abs(self.summary_df['uwb_timestamp'] - self.summary_df['imu_timestamp'])
        self.summary_df = self.summary_df.sort_values('time_diff')
        self.summary_df = self.summary_df.drop_duplicates(subset=['uwb_sequence', 'imu_sequence'], keep='first')

        # Sort by UWB sequence
        self.summary_df = self.summary_df.sort_values('uwb_sequence')

        # Remove unnecessary columns
        self.summary_df = self.summary_df[['uwb_sequence', 'imu_sequence']]

    def write_summary(self):
        # Save the summary DataFrame as imu_uwb_sequence_matching.csv
        self.summary_df.to_csv(self.summary_file, index=False)
        print(f"Processing complete. Sequence matching summary saved as {self.summary_file}")
        print(f"Total pairs after removing duplicates: {len(self.summary_df)}")

    def run(self):
        print("Reading data...")
        self.read_data()
        print("Synchronizing...")
        self.synchronize()
        print("Writing summary...")
        self.write_summary()

def main():
    parser = argparse.ArgumentParser(description="Create UWB and IMU sequence matching summary.")
    parser.add_argument("input_dir", help="Directory containing the input CSV files")
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Error: {args.input_dir} is not a valid directory.")
        return

    synchronizer = IMUUWBSynchronizer(args.input_dir)
    synchronizer.run()

if __name__ == "__main__":
    main()