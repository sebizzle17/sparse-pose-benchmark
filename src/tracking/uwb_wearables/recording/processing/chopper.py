from misc.directory_scanner import scan_strict, scan_inclusive
import polars as pl
import os
import subprocess


def segment_dataframes(imu_df, uwb_df, sequence_df, segment_duration=30):
    """Segments dataframes into chunks based on time duration"""
    # Get start and end times from IMU
    start_time = imu_df['timestamp'].min()
    end_time = imu_df['timestamp'].max()
    
    segments = []
    current_time = start_time
    segment_num = 0
    
    while current_time < end_time:
        segment_end = current_time + segment_duration
        
        # 1. First segment IMU data
        imu_segment = imu_df.filter(
            (pl.col('timestamp') >= current_time)
        ).filter(
            (pl.col('timestamp') <= segment_end)
        )
        
        # 2. Get sequence ranges from IMU segment
        min_imu_seq = imu_segment['sequence'].min()
        max_imu_seq = imu_segment['sequence'].max()
        
        # 3. Get matching sequence entries for this IMU segment
        seq_segment = sequence_df.filter(
            (pl.col('imu_sequence') >= min_imu_seq) & 
            (pl.col('imu_sequence') <= max_imu_seq)
        )
        
        # 4. Use the sequence matching to get UWB data
        uwb_sequences = seq_segment['uwb_sequence'].unique()
        uwb_segment = uwb_df.filter(
            pl.col('sequence').is_in(uwb_sequences)
        )
        
        if len(imu_segment) > 0 and len(uwb_segment) > 0:
            segments.append({
                'imu': imu_segment,
                'uwb': uwb_segment,
                'sequence': seq_segment,
                'segment_num': segment_num
            })
            segment_num += 1
        
        # Move to next segment, starting after the last timestamp we processed
        current_time = imu_segment['timestamp'].max()
    
    return segments
def main():
    root_directory = "../rosbags"
    directories = scan_inclusive(root_directory)
    
    for directory in directories:
        print(f"Processing directory: {directory}")
        
        # Load the CSV files
        try:
            imu_df = pl.read_csv(os.path.join(directory, "processed_imu.csv"))
            uwb_df = pl.read_csv(os.path.join(directory, "processed_uwb.csv"))
            sequence_df = pl.read_csv(os.path.join(directory, "imu_uwb_sequence_matching.csv"))
        except Exception as e:
            print(f"Error loading files in {directory}: {e}")
            continue
        
        # Segment the data
        segments = segment_dataframes(imu_df, uwb_df, sequence_df)
        
        sub_directory = os.path.join(directory, "segments")
        os.makedirs(sub_directory, exist_ok=True)
        # Save segmented data

        # Save segmented data
        for segment in segments:
            segment_prefix = f"{segment['segment_num']:02d}_"
            
            # Save segments
            segment['imu'].write_parquet(os.path.join(sub_directory, f"{segment_prefix}processed_imu.parquet"))
            segment['uwb'].write_parquet(os.path.join(sub_directory, f"{segment_prefix}processed_uwb.parquet"))
            segment['sequence'].write_parquet(os.path.join(sub_directory, f"{segment_prefix}imu_uwb_sequence_matching.parquet"))
        
        current_dir = os.getcwd()

        # After processing each directory, call reprocess_segments.py
        # print(f"\nReprocessing segments in {directory}...")
        # try:
        #     cmd = ["python3", "-m", "utils.reprocess_segments", directory]
        #     # if args.plot:
        #     # cmd.append("-p")
        #     print(f"Running command: {' '.join(cmd)}")
            
        #     # Add the current directory to PYTHONPATH
        #     env = os.environ.copy()
        #     env["PYTHONPATH"] = current_dir + ":" + env.get("PYTHONPATH", "")
            
        #     subprocess.run(cmd, check=True, env=env, cwd=current_dir)
        # except subprocess.CalledProcessError as e:
        #     print(f"Error reprocessing segments in {directory}: {e}")
        #     continue
        # except Exception as e:
        #     print(f"Unexpected error while reprocessing segments in {directory}: {e}")
        #     continue

        # for segment in segments:
        #     segment_prefix = f"{segment['segment_num']:02d}_"
            
        #     # Save IMU segment
        #     imu_path = os.path.join(sub_directory, f"{segment_prefix}processed_imu.csv")
        #     segment['imu'].write_csv(imu_path)
            
        #     # Save UWB segment
        #     uwb_path = os.path.join(sub_directory, f"{segment_prefix}processed_uwb.csv")
        #     segment['uwb'].write_csv(uwb_path)
            
        #     # Save sequence matching segment
        #     seq_path = os.path.join(sub_directory, f"{segment_prefix}imu_uwb_sequence_matching.csv")
        #     segment['sequence'].write_csv(seq_path)
            
            # print(f"Saved segment {segment['segment_num']} to {sub_directory}")

if __name__ == "__main__":
    main()