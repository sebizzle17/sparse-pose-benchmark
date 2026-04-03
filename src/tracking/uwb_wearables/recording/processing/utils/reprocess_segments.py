import os
import polars as pl
from utils.orientation_estimator import OrientationEstimator
import argparse

def process_segment(imu_path: str, output_dir: str, plot: bool):
    """Process a single IMU segment file"""
    print(f"\nProcessing {imu_path}...")
    
    # Load the parquet file
    df = pl.read_parquet(imu_path)
    
    # Initialize orientation estimator
    estimator = OrientationEstimator(df)
    estimator.set_estimation_method('vqf')
    
    # Estimate orientation
    print("Estimating orientation...")
    estimator.estimate_orientation()
    
    # Get processed dataframe
    processed_df = estimator.get_processed_df()

    segment_name = os.path.splitext(os.path.basename(imu_path))[0]
    if plot:
        # Create plots directory for this segment
        plot_dir = os.path.join(output_dir, 'plots', segment_name)
        os.makedirs(plot_dir, exist_ok=True)
        
        # Generate plots
        print("Generating quaternion plots...")
        estimator.plot_quaternions(plot_dir)
        
        print("Generating acceleration plots...")
        estimator.plot_global_acceleration(plot_dir)
        
    # Save processed data
    output_path = os.path.join(output_dir, f"{segment_name}_reprocessed.parquet")
    processed_df.write_parquet(output_path)
    print(f"Saved processed data to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Reprocess segmented IMU data with orientation estimation")
    parser.add_argument("directory", help="Root directory containing the segments subdirectory")
    parser.add_argument("-p", "--plot", action="store_true", help="Enable plotting")
    
    args = parser.parse_args()
    
    # Find segments directory
    segments_dir = os.path.join(args.directory, "segments")
    if not os.path.exists(segments_dir):
        print(f"Error: segments directory not found in {args.directory}")
        return
    
    # Create output directory
    output_dir = os.path.join(args.directory, "segments")
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all IMU parquet files in segments directory
    imu_files = [f for f in os.listdir(segments_dir) if f.endswith('processed_imu.parquet')]
    
    if not imu_files:
        print("No IMU parquet files found in segments directory")
        return
    
    print(f"Found {len(imu_files)} IMU segment files")
    
    # Process each file
    for imu_file in imu_files:
        imu_path = os.path.join(segments_dir, imu_file)
        process_segment(imu_path, output_dir, args.plot)

if __name__ == "__main__":
    main()