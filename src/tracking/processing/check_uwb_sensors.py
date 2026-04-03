# Check UWB sensor data from processed_uwb.csv
from config import paths
import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

if __name__ == "__main__":
    processed_uwb_path = os.path.join(paths.imu_uwb_opt_raw_data, paths.current_subject_folder, 'processed_uwb.csv')

    # Load CSV
    df = pd.read_csv(processed_uwb_path)

    required_cols = ["timestamp", "distance", "distance_gt", "distance_cal", "distance_filt", "endpoints"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Output folder
    out_dir = os.path.join(paths.imu_uwb_opt_raw_data, paths.current_subject_folder, "calibrated_uwb_plots")
    os.makedirs(out_dir, exist_ok=True)

    # Group by endpoints
    for ep, subdf in df.groupby("endpoints"):
        subdf = subdf.sort_values("timestamp").reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(subdf["timestamp"], subdf["distance"], label="Sensor", linewidth=1)
        ax.plot(subdf["timestamp"], subdf["distance_gt"], label="OptiTrack", linewidth=1)
        ax.plot(subdf["timestamp"], subdf["distance_cal"], label="Calibrated", linewidth=1)
        ax.plot(subdf["timestamp"], subdf["distance_filt"], label="Filtered", linewidth=1)

        ax.set_title(f"Sensor Pair {ep}")
        ax.set_xlabel("Timestamp (raw)")
        ax.set_ylabel("Distance (m)")
        ax.legend()
        ax.grid(True)

        save_path = os.path.join(out_dir, f"pair_{ep}.png")
        fig.savefig(save_path, dpi=150)
        plt.show()
    
    print(f"UWB sensor plots saved to {out_dir}")