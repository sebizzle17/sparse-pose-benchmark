'''
IMU is 104 Hz, UWB 40 Hz
this script:
resample the data to 60 Hz
sequence map from IMU to UWB


processed_imu.csv: 

timestamp,device,sequence,
ax,ay,az,gx,gy,gz,mx,my,mz,     ---- raw IMU data (not transformed)
x_gt,y_gt,z_gt,                 ----optitrack position
qx_gt,qy_gt,qz_gt,qw_gt,        ----optitrack orientation
qw,qx,qy,qz,                    ---- estimated IMU orientation 
ax_world_no_gravity,ay_world_no_gravity,az_world_no_gravity ----acceleration in world frame without the gravity vector


-------- processed_uwb.csv:--------
timestamp (in seconds) 
endpoints: 66 numbers ( 1 = distance 0-1, 12 = distance 1-2, 1011 = distance 10-11, etc. ) 
    device 0..11: 
    0-: 1:0-1, 2:0-2, 11:0-11, 
    1-: 12:1-2, 13:1-3,111:1-11
    2-:   23..29, 210, 211
    9-: 910 911
    10-: 1011

sequence = sequence number of uwb measurement 
distance = raw distance

distance_cal = calibrated distance
distance_filt = final filtered distance (final distance) 

temperature, voltage (you can ignore them)
----------------
imu_uwb_sequence_matching.csv sync the imu and uwb
'''
import numpy as np
import os
import pandas as pd
import glob
from config import paths
from config import settings
import argparse

def map_imu_uwb(matching_path, save_path):
    # mapping from imu to uwb
    imu_to_uwb_mapping = {}
    
    match_df = pd.read_csv(matching_path)
    
    for imu_seq in range(match_df['imu_sequence'].min(), match_df['imu_sequence'].max() + 1):
        # Find the corresponding UWB sequence for this IMU sequence
        closest_match = match_df[match_df['imu_sequence'] <= imu_seq].iloc[-1]  # Get the row where IMU is less than or equal to current IMU
        uwb_seq = closest_match['uwb_sequence']  # Get corresponding UWB sequence
        imu_to_uwb_mapping[imu_seq] = uwb_seq

    mapping_df = pd.DataFrame(list(imu_to_uwb_mapping.items()), columns=['imu_sequence', 'uwb_sequence'])
    
    mapping_df.to_csv(save_path, index=False)
    print(f"mapping from imu to uwb is saved at {save_path}")

def resample_imu(imu_path, save_path):
    # resample imu 104Hz to 60Hz

    imu_df = pd.read_csv(imu_path)

    # correct current timestamps for all devices:
    start_time = imu_df['timestamp'].iloc[0]
    curr_intv = 1000/104
    total = len(imu_df)/settings.S # number of frames in total
    curr_timestamp = list(np.linspace(start_time, start_time + curr_intv * (total - 1), int(total)))
    imu_df['timestamp'] = np.repeat(curr_timestamp, settings.S)

    # new timestamp for 60 Hz:
    target_interval = 1000 / 60  # 60 FPS -> 16.67 ms per frame
    target_timestamps = list(np.arange(imu_df['timestamp'].iloc[0], imu_df['timestamp'].iloc[-1], target_interval))
    
    # Find the closest timestamps from the original data
    closest_indices = np.searchsorted(curr_timestamp, target_timestamps, side='left')
    adjusted_indices = closest_indices * settings.S 
    combined_indices = adjusted_indices[:, None] + np.arange(settings.S)  # Create a 2D array for broadcasting [0] -> [ 0,   1,   2,   ..., N-1]
    combined_indices_flat = sorted(combined_indices.flatten())
    
    resample_imu_df = imu_df.iloc[combined_indices_flat]
    resample_imu_df.to_csv(save_path, index=False) 
    print(f'resampled imu is saved at {save_path}')

def process_subject(take_folder):
    print('reading ', take_folder, " ...")
    take_name = os.path.basename(take_folder)
    save_dir = os.path.join(processed_dir, take_name)

    os.makedirs(save_dir, exist_ok=True)

    uwb2imu = os.path.join(take_folder, 'imu_uwb_sequence_matching.csv')
    imu2uwb = os.path.join(save_dir, 'map_imu_uwb.csv')

    raw_imu = os.path.join(take_folder, 'processed_imu.csv')
    resampled_imu = os.path.join(save_dir, 'imu_60hz.csv')

    if not os.path.exists(uwb2imu) or not os.path.exists(raw_imu):
        print(f"[SKIP] Missing files in {take_name}")
        return

    print("mapping imu to uwb ...")
    map_imu_uwb(uwb2imu, imu2uwb)

    print("resampling imu to 60Hz ...")
    resample_imu(raw_imu, resampled_imu)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dir-eval",
        action="store_true",
        help="If set, process all subject folders inside raw IMU directory"
    )
    args = parser.parse_args()

    dir = paths.imu_uwb_opt_raw_data
    processed_dir = paths.imu_uwb_opt_processed_data

    if args.dir_eval:
        subjects = sorted([
            os.path.join(dir, d)
            for d in os.listdir(dir)
            if os.path.isdir(os.path.join(dir, d))
        ])
        print(f"Running directory evaluation on {len(subjects)} sequences")
        for take_folder in subjects:
            process_subject(take_folder)
    else:
        take_folder = os.path.join(dir, paths.current_subject_folder)
        process_subject(take_folder)
