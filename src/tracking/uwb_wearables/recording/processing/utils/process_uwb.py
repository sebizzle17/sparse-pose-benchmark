import polars as pl
import numpy as np
import argparse
import os
import re
import matplotlib.pyplot as plt
from glob import glob
from scipy import signal
from misc.file_management import reorder_pl_dataframe_column

class UWBProcessor:
    def __init__(self, input_dir, fill_method='nan', calibration_file=None):
        self.input_file = os.path.join(input_dir, "uwb.csv")
        self.output_file = os.path.join(input_dir, "processed_uwb.csv")
        self.analysis_file = os.path.join(input_dir, "processing_analysis_uwb.csv")
        self.df = None
        self.result = None
        self.fill_method = fill_method
        self.calibration_file = calibration_file
        self.calibration_data = None
        self.cutoff_freq = 2
        self.filter_order = 4
        self.accepted_endpoints = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 110, 111, 
                                   23, 24, 25, 26, 27, 28, 29, 210, 211, 34, 35, 36, 37, 38, 39, 310, 311, 
                                   45, 46, 47, 48, 49, 410, 411, 56, 57, 58, 59, 510, 511, 67, 68, 69, 610, 611, 
                                   78, 79, 710, 711, 89, 810, 811, 910, 911, 1011]
        self.D_MIN = 0.0
        self.D_MAX = 10.0

    def read_csv(self):
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(f"Input file not found: {self.input_file}")
        self.df = pl.read_csv(self.input_file)

    def filter_endpoints(self):
        if self.df is None:
            raise ValueError("No data loaded. Call read_csv() first.")
        
        self.df = self.df.filter(pl.col("endpoints").is_in(self.accepted_endpoints))

    def filter_distance(self):
        if self.df is None:
            raise ValueError("No data loaded. Call read_csv() first.")
        
        self.df = self.df.filter((pl.col("distance") >= self.D_MIN) & (pl.col("distance") <= self.D_MAX))

    def process_data(self):
        if self.df is None:
            raise ValueError("No data loaded. Call read_csv() first.")

        # Convert timestamp to float for proper comparison
        self.df = self.df.with_columns(pl.col("timestamp").cast(pl.Float64()))

        # Group by sequence and find the minimum timestamp for each group
        min_timestamps = self.df.group_by("sequence").agg(
            pl.col("timestamp").min().alias("min_timestamp")
        )

        # Join the original dataframe with the min_timestamps dataframe
        self.result = self.df.join(min_timestamps, on="sequence")

        # Replace the original timestamp with the minimum timestamp
        self.result = self.result.with_columns(
            pl.col("min_timestamp").alias("timestamp")
        ).drop("min_timestamp")

        # Sort the result by sequence and the original timestamp to maintain the original order within each sequence
        self.result = self.result.sort(["sequence", "timestamp"])

    def add_missing_endpoints(self):
        if self.result is None:
            raise ValueError("No processed data. Call process_data() first.")

        # Get unique sequences
        sequences = self.result["sequence"].unique().to_list()

        # Create a DataFrame with all combinations of sequences and accepted endpoints
        all_combinations = pl.DataFrame({
            "sequence": np.repeat(sequences, len(self.accepted_endpoints)),
            "endpoints": np.tile(self.accepted_endpoints, len(sequences))
        })

        # Left join with the result DataFrame
        complete_df = all_combinations.join(
            self.result, 
            on=["sequence", "endpoints"], 
            how="left"
        )

        # Fill missing timestamps
        timestamp_by_sequence = self.result.group_by("sequence").agg(
            pl.col("timestamp").first().alias("sequence_timestamp")
        )
        complete_df = complete_df.join(timestamp_by_sequence, on="sequence", how="left")
        complete_df = complete_df.with_columns(
            pl.when(pl.col("timestamp").is_null())
            .then(pl.col("sequence_timestamp"))
            .otherwise(pl.col("timestamp"))
            .alias("timestamp")
        ).drop("sequence_timestamp")

        # Fill other columns based on the fill_method
        float_columns = ["distance", "distance_gt", "temperature", "voltage"]
        if self.fill_method == 'nan':
            complete_df = complete_df.with_columns([
                pl.when(pl.col(col).is_null())
                .then(pl.lit(float("nan")))
                .otherwise(pl.col(col))
                .alias(col)
                for col in float_columns
            ])
        else:  # fill_method == 'value'
            # Sort by sequence and endpoints to ensure correct order for filling
            complete_df = complete_df.sort(["endpoints", "sequence"])
            
            # Custom fill using Polars operations
            for col in float_columns:
                complete_df = complete_df.with_columns([
                    pl.when(pl.col(col).is_null())
                    .then(
                        pl.col(col).fill_null(strategy="forward")
                        .over("endpoints")
                        .fill_null(0.0)
                    )
                    .otherwise(pl.col(col))
                    .alias(col)
                ])

        self.result = complete_df.sort(["sequence", "endpoints"])

    def load_calibration(self):
        if not os.path.exists(self.calibration_file):
            raise FileNotFoundError(f"Calibration file not found: {self.calibration_file}")
        self.calibration_data = pl.read_csv(self.calibration_file)

    def apply_calibration(self):
        if self.calibration_data is None:
            raise ValueError("No calibration data loaded. Call load_calibration() first.")

        # Convert calibration data to a dictionary for faster lookup
        cal_dict = {row['endpoint']: (row['slope'], row['intercept']) 
                    for row in self.calibration_data.to_dicts()}

        def calibrate(endpoint, distance):
            if endpoint in cal_dict:
                slope, intercept = cal_dict[endpoint]
                return slope * distance + intercept
            return distance  # No calibration for this endpoint, return original distance

        # Apply calibration using a list comprehension
        calibrated_distances = [
            calibrate(row['endpoints'], row['distance'])
            for row in self.result.to_dicts()
        ]

        # Add the new column to the DataFrame
        self.result = self.result.with_columns([
            pl.Series(calibrated_distances).alias('distance_cal')
        ])
    
    def apply_lowpass_filter(self):
        def butter_lowpass_filter(timestamps, data):
            # Calculate the Nyquist frequency (half the sampling rate)
            sampling_rate = 1 / np.mean(np.diff(timestamps))
            nyquist = 0.5 * sampling_rate
            normal_cutoff = self.cutoff_freq / nyquist
            
            # Design the Butterworth filter
            b, a = signal.butter(self.filter_order, normal_cutoff, btype='low', analog=False)
            
            # Apply the filter
            filtered_data = signal.filtfilt(b, a, data)
            return filtered_data

        # Process each endpoint separately
        filtered_data = []
        for endpoint in self.result['endpoints'].unique():
            group = self.result.filter(pl.col('endpoints') == endpoint).sort('timestamp')
            
            # Extract data as NumPy arrays
            timestamps = group['timestamp'].to_numpy()
            distances = group['distance_cal'].to_numpy()
            
            # Apply filter
            filtered_distances = butter_lowpass_filter(timestamps, distances)
            
            # Create a new DataFrame with filtered data
            filtered_group = group.with_columns([
                pl.Series(name='distance_cal', values=filtered_distances)
            ])
            
            filtered_data.append(filtered_group)

        # Combine all filtered data
        self.result = pl.concat(filtered_data).sort(['sequence', 'endpoints'])
        
        self.result = reorder_pl_dataframe_column(self.result, 4, 'distance_cal')

    def analyze_endpoints(self):
        if self.result is None:
            raise ValueError("No processed data. Call process_data() first.")

        # Calculate min, max, count, and RMSE for each endpoint
        analysis = self.result.group_by("endpoints").agg([
            pl.col("distance").min().alias("min_distance"),
            pl.col("distance").max().alias("max_distance"),
            pl.count().alias("count"),
            ((pl.col("distance_cal") - pl.col("distance_gt")) ** 2).mean().sqrt().alias("rmse")
        ])

        # Calculate time range
        time_range = self.result["timestamp"].max() - self.result["timestamp"].min()
        time_range_seconds = time_range

        # Calculate average frequency (count / time range in seconds)
        analysis = analysis.with_columns([
            (pl.col("count") / time_range_seconds).alias("avg_frequency")
        ])

        return analysis

    def write_csv(self):
        if self.result is None:
            raise ValueError("No processed data. Call process_data() first.")

        self.result.write_csv(self.output_file)

    def plot_data(self):
        if self.result is None:
            raise ValueError("No processed data. Call process_data() first.")

        # Create a directory for saving plots
        plots_dir = os.path.join(os.path.dirname(self.output_file), 'plots')
        os.makedirs(plots_dir, exist_ok=True)

        # Get unique endpoints
        endpoints = self.result['endpoints'].unique().sort()

        for endpoint in endpoints:
            data = self.result.filter(pl.col("endpoints") == endpoint)
            
            plt.figure(figsize=(12, 6))
            plt.plot(data["timestamp"], data["distance"], '1', color='blue', alpha=0.3, label='Original Distance')
            plt.plot(data["timestamp"], data["distance_gt"], color='black', alpha=0.3, label='Ground Truth Distance')
            plt.plot(data["timestamp"], data["distance_cal"], '-', color='orange', label='Calibrated/Filtered Distance')
            
            plt.title(f'Distances for Endpoint {endpoint}')
            plt.xlabel('Timestamp')
            plt.ylabel('Distance')
            plt.legend()
            plt.grid(True)
            
            # Save the plot
            # plt.savefig(os.path.join(plots_dir, f'endpoint_{endpoint}_plot.png'))
            # plt.close()
            plt.show()

        print(f"Plots saved in {plots_dir}")
    
    def run_imu_uwb_filtering(self):
        # dummy for now, just create the column and populate with NaN
        self.result = self.result.with_columns(pl.lit(None).alias("distance_filt"))
        
    def run(self, plot=False):
        self.read_csv()
        self.filter_endpoints()
        self.filter_distance()
        self.process_data()
        self.add_missing_endpoints()
        self.load_calibration()
        self.apply_calibration()
        self.apply_lowpass_filter()
        
        self.run_imu_uwb_filtering()

        self.result = self.result.select(['timestamp', 'endpoints', 'sequence', 
                                          'distance', 'distance_gt', 'distance_cal', 
                                          'distance_filt', 'temperature', 'voltage'])
        
        self.result = self.result.with_columns(pl.col('endpoints').cast(pl.Int64))
        # Perform analysis
        analysis = self.analyze_endpoints()
        
        # Print analysis results
        print("Endpoint Analysis:")
        print(analysis)
        
        # Save analysis results to CSV
        analysis.write_csv(self.analysis_file)
        print(f"Analysis results saved to {self.analysis_file}")
        
        # Save data to CSV
        self.write_csv()
        print(f"Processing complete. Results written to {self.output_file}")

        if plot:
            self.plot_data()


def main():
    parser = argparse.ArgumentParser(description="Process UWB CSV file in the specified directory.")
    parser.add_argument("input_dir", help="Directory containing the input 'uwb.csv' file")
    parser.add_argument("-f", "--fill", choices=['nan', 'value'], default='value',
                        help="Method to fill missing values: 'nan' for NaN, 'value' for last observed value")
    parser.add_argument("-p", "--plot", action="store_true", help="Generate a plot of the data")
    parser.add_argument("-c", "--calibration", default="date", 
                        help="Specify path to calibration file")
    args = parser.parse_args()
    print(args)

    if args.calibration == "date":
        # Extract date from input_dir
        date_match = re.search(r'(\d{4}_\d{2}_\d{2})', args.input_dir)
        if date_match:
            calibration_date = date_match.group(1)
        else:
            raise ValueError("Could not extract date from input directory. Please specify a calibration file.")
        processor = UWBProcessor(args.input_dir, fill_method=args.fill, calibration_date=calibration_date)
    else:
        processor = UWBProcessor(args.input_dir, fill_method=args.fill, specific_calibration=args.calibration)

    processor.run(plot=args.plot)


if __name__ == "__main__":
    main()