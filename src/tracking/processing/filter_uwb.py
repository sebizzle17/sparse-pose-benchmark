import numpy as np
import os
import pandas as pd
import glob
from scipy import signal
from config import paths
import matplotlib.pyplot as plt

def plot_uwb_before_after(uwb_df, result_df, endpoints_to_plot=None):
    """Visualize before/after UWB distances for a subset of endpoints.

    Args:
        uwb_df: Original UWB dataframe (before filtering/gap filling).
        result_df: Processed UWB dataframe (after filtering/gap filling).
        endpoints_to_plot: Optional list of endpoint strings (e.g., ["01", "12"]).
                           If None, the first few unique endpoints are used.
    """
    # Color cycle for endpoints (repeats automatically if more endpoints exist)
    colors = [
        "green", "blue", "red", "purple", "orange", "cyan",
    ]
    # Determine which endpoints to plot
    unique_endpoints = list(uwb_df["endpoints"].unique())
    print(f"Available endpoints: {unique_endpoints}")
    if endpoints_to_plot is None:
        # Take at most 4 endpoints to keep the plot readable
        endpoints_to_plot = [3, 14, 25]

    print(f"Visualizing endpoints: {endpoints_to_plot}")

    plt.figure(figsize=(20, 10))

    for ep in endpoints_to_plot:
        mask = uwb_df["endpoints"] == ep
        if not mask.any():
            continue

        ts = uwb_df.loc[mask, "timestamp"].values
        dist_before = uwb_df.loc[mask, "distance_cal"].values
        dist_after = result_df.loc[mask, "distance_filt"].values

        # Determine color index by position in endpoints list
        idx = endpoints_to_plot.index(ep) % len(colors)
        c = colors[idx]

        plt.plot(ts, dist_before, color=c, label=f"{ep} before", linewidth=1)
        plt.plot(ts, dist_after, color=c, linestyle="--", label=f"{ep} after", linewidth=1)

    plt.title("UWB distances before/after filtering and gap filling")
    plt.xlabel("Timestamp")
    plt.ylabel("Distance [m]")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def low_pass_filter(data, cutoff_freq=5, sampling_rate=40, order=4):
    """
    Apply a low-pass Butterworth filter to the data
    
    Args:
        data: Input signal
        cutoff_freq: Cutoff frequency in Hz
        sampling_rate: Sampling rate of the signal in Hz
        order: Filter order
    
    Returns:
        Filtered signal
    """
    nyquist = sampling_rate / 2
    normal_cutoff = cutoff_freq / nyquist
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    filtered_data = signal.filtfilt(b, a, data)
    return filtered_data

def detect_and_fill_gaps(timestamps, distance_cal, distance_gt, gap_threshold=0.5, max_gap=3.0):
    """
    Detect gaps (same value for more than gap_threshold seconds) and replace with distance_gt
    Only replace if gap duration is less than max_gap, otherwise print warning
    
    Args:
        timestamps: Array of timestamps
        distance_cal: Array of calibrated distances
        distance_gt: Array of ground truth distances
        gap_threshold: Minimum duration (in seconds) to consider as a gap
        max_gap: Maximum gap duration (in seconds) to replace. Longer gaps trigger warning
    
    Returns:
        Array with gaps filled
    """
    distance_filled = distance_cal.copy()
    n = len(distance_cal)
    
    i = 0
    while i < n:
        # Find consecutive points with the same value
        current_value = distance_cal[i]
        j = i + 1
        
        # Continue while we have the same value
        while j < n and distance_cal[j] == current_value:
            j += 1
        
        # Check if the duration exceeds the threshold
        if j > i + 1:  # We have at least 2 consecutive same values
            duration = timestamps[j-1] - timestamps[i]
            
            if duration > gap_threshold:
                if duration < max_gap:
                    # This is a gap, replace with distance_gt
                    print(f"Gap detected and filled: value={current_value:.4f}, duration={duration:.3f}s, from index {i} to {j-1}")
                    distance_filled[i:j] = distance_gt[i:j]
                else:
                    # Gap too long - print warning but do not replace
                    print(f"WARNING: Gap too long (>{max_gap}s): value={current_value:.4f}, duration={duration:.3f}s, from index {i} to {j-1} - NOT REPLACED")
        
        i = j if j > i + 1 else i + 1
    
    return distance_filled

def replace_gaps(uwb_path, save_path, visualize=False):
    """
    Process UWB: low-pass, detect and fill gaps
    Output has same structure as input with distance_filt values
    
    Args:
        uwb_path: Path to processed_uwb.csv
        save_path: Path to save the processed data
    """
    # Read the UWB data
    uwb_df = pd.read_csv(uwb_path)
    
    # Create a copy to modify
    result_df = uwb_df.copy()
    
    # Get unique endpoints
    unique_endpoints = uwb_df['endpoints'].unique()
    
    print(f"Processing {len(unique_endpoints)} unique endpoints...")
    
    # Process each endpoint separately
    for endpoint in unique_endpoints:
        print(f"Processing endpoint {endpoint} ")   
        
        # Get data for this endpoint
        mask = uwb_df['endpoints'] == endpoint
        ep_indices = np.where(mask)[0]
        
        if len(ep_indices) == 0:
            continue
        
        ep_timestamps = uwb_df.loc[mask, 'timestamp'].values
        ep_distance_cal = uwb_df.loc[mask, 'distance_cal'].values
        ep_distance_gt = uwb_df.loc[mask, 'distance_gt'].values
        
        if len(ep_distance_cal) == 0:
            print(f"  No valid data, skipping...")
            continue
        
        # distance_filtered = low_pass_filter(ep_distance_cal, cutoff_freq=5, sampling_rate=40) # already done in rosbag processing
        distance_final = detect_and_fill_gaps(ep_timestamps, ep_distance_cal, ep_distance_gt, 
                                              gap_threshold=0.2, max_gap=3.0)
        
        # Update the result dataframe with processed values
        result_df.loc[mask, 'distance_filt'] = distance_final
    
    # Save to CSV with same structure as input
    result_df.to_csv(save_path, index=False)
    print(f"\Replaced (if any) UWB data saved at {save_path}")

    if visualize:
        # Visualize a subset of endpoints (default: first few unique endpoints)
        plot_uwb_before_after(uwb_df, result_df)

    return result_df

def main():
    # Main processing loop
    dir = paths.imu_uwb_opt_raw_data
    folder_name = paths.current_subject_folder
    save_dir = os.path.join(dir, folder_name)
    raw_uwb = os.path.join(save_dir, 'processed_uwb.csv')
    
    if not os.path.exists(raw_uwb):
        print(f"Warning: {raw_uwb} not found")
        return
    
    # Replace Gaps and low-pass filtering
    print("Starting gap replacement")
    replace_gaps(raw_uwb, raw_uwb, visualize=True)


if __name__ == "__main__":
    main()