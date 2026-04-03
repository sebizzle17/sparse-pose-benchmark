import os 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from config import paths, settings

def get_subject_stats(output_dir, valid_subjects, shapes_df):
    """
    Compute height/weight statistics per real subject (HA, ...).

    valid_subjects: list like ['HA01', 'HB03', ...]
    shapes_df: DataFrame with columns ['name', 'height_cm', 'weight_kg', ...]
               where 'name' contains entries like HA01, HB02, etc.

    For each real subject prefix (first two letters), the FIRST matching row
    in shapes_df is taken as the representative subject shape.
    """

    # --- Extract real subject IDs (first two letters) ---
    real_subjects = sorted({s[:2] for s in valid_subjects})
    print(f"Real subjects found: {real_subjects}")

    rows = []

    for subj in real_subjects:
        # Find first row whose name starts with subject prefix (robust to whitespace)
        name_clean = shapes_df["name"].astype(str).str.strip()
        match = shapes_df[name_clean.str.startswith(subj)]

        if match.empty:
            print(f"[WARN] No shape entry found for subject {subj}")
            continue

        row = match.iloc[0]

        rows.append({
            "subject": subj,
            "height_cm": float(row["height_cm"]),
            "weight_kg": float(row["weight_kg"]),
        })

    stats_df = pd.DataFrame(rows)

    if stats_df.empty:
        raise RuntimeError("No subject statistics could be computed.")

    # --- Compute statistics ---
    summary = {
        "height_cm": {
            "min": stats_df["height_cm"].min(),
            "max": stats_df["height_cm"].max(),
            "mean": stats_df["height_cm"].mean(),
            "std": stats_df["height_cm"].std(),
        },
        "weight_kg": {
            "min": stats_df["weight_kg"].min(),
            "max": stats_df["weight_kg"].max(),
            "mean": stats_df["weight_kg"].mean(),
            "std": stats_df["weight_kg"].std(),
        },
    }

    # --- Save CSV ---
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, "subject_height_weight_stats.csv")
    # stats_df.to_csv(out_csv, index=False)

    # --- Pretty print for thesis/debug ---
    print("\n=== Subject Statistics (one entry per person) ===")
    print(stats_df)

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"{k}:")
        for sk, sv in v.items():
            print(f"  {sk}: {sv:.2f}")

    return stats_df, summary

def plot_orientation_errors(subject_path, sensor_id: int):
    """
    Plot orientation errors for a specific sensor using the CSV files.
    Columns: time, sensor, error_deg
    """

    files = {
        "Sensor_GroundTruth": "ori_error_sensor_optitrack.csv",
        "Sensor_SMPL": "ori_error_sensor_smpl.csv",
        "GroundTruth_SMPL": "ori_error_smpl_optitrack.csv",

        "SensorVertex_GroundTruthVertex": "ori_error_sensorvertex_optitrackvertex.csv",
        "SMPL_SensorVertex": "ori_error_sensorvertex_smpl.csv",
        "SMPL_GroundTruthVertex": "ori_error_smpl_optitrackvertex.csv",
    }

    data = {}

    for label, filename in files.items():
        path = os.path.join(subject_path, filename)
        if not os.path.exists(path):
            print(f"Missing file: {path}")
            return
        
        df = pd.read_csv(path)

        # Use the full CSV, filter only by sensor
        df_sensor = df[df['sensor'] == sensor_id]
        if df_sensor.empty:
            print(f"No data for sensor {sensor_id} in {filename}")
            return
        
        data[label] = (df_sensor['time'].values, df_sensor['error_deg'].values)


    # --- Define plot groups (each entry = one figure) ---
    plot_groups = [
        ["Sensor_GroundTruth", "SensorVertex_GroundTruthVertex"],
        ["GroundTruth_SMPL", "SMPL_GroundTruthVertex"],
        ["GroundTruth_SMPL", "Sensor_SMPL"],
    ]

    # --- Loop over plot groups ---
    for group in plot_groups:
        plt.figure(figsize=(10,6))

        for key in group:
            if key not in data:
                print(f"Skipping missing data stream: {key}")
                continue

            t, err = data[key]
            plt.plot(t, err, label=key.replace("_", " "))

        plt.xlabel("Time [s]")
        plt.ylabel("Orientation Error [°]")
        plt.title(f"Orientation Error - Sensor {sensor_id}")
        plt.legend()
        plt.grid(alpha=0.3)

        # --- Save figure in /figs ---
        fig_dir = os.path.join(subject_path, "figs")
        os.makedirs(fig_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        group_name = "_".join(group)
        save_path = os.path.join(
            fig_dir,
            f"{timestamp}_ori_error_{group_name}_S{sensor_id}.png"
        )

        plt.savefig(save_path, dpi=300)
        plt.show()
        plt.close()

        print(f"Saved plot to {save_path}")

    # (Saving/showing handled in the above loop)


def get_pos_error(valid_sequences, results_dir):
    """
    Aggregate position error statistics over all valid sequences.

    Files:
        pos_error_<category>.csv

    CSV header:
        sensor, mean_error_m, std_error_m

    Notes:
        - One CSV per sequence and category
        - Values are already aggregated per sequence
        - Aggregate again over sequences
        - Results are reported in centimeters (cm)

    Computes per category:
        1) Per-sensor mean / std of position error [cm]
        2) Overall mean / std (all sensors & sequences) [cm]
    """

    import glob
    import os
    import numpy as np
    import pandas as pd

    # category -> sensor -> list of mean_error_m values
    stats = {}

    for seq in valid_sequences:
        seq_dir = os.path.join(results_dir, seq)
        pos_files = glob.glob(os.path.join(seq_dir, "pos_error_*.csv"))

        if not pos_files:
            print(f"[WARN] No position error files for {seq}")
            continue

        for path in pos_files:
            category = os.path.basename(path).replace("pos_error_", "").replace(".csv", "")
            df = pd.read_csv(path)

            if df.empty:
                continue

            required_cols = {"sensor", "mean_error_m"}
            if not required_cols.issubset(df.columns):
                print(f"[WARN] Unexpected CSV format in {path}")
                continue

            stats.setdefault(category, {})

            for _, row in df.iterrows():
                sensor = int(row["sensor"])
                val_m = float(row["mean_error_m"])

                if not np.isfinite(val_m):
                    continue

                stats[category].setdefault(sensor, []).append(val_m)

    if not stats:
        raise RuntimeError("No position error statistics could be collected.")

    # ------------------------------------------------------------------
    # Print & aggregate statistics
    # ------------------------------------------------------------------
    summary = {}

    print("\n=== Position Error Statistics [cm] ===")

    for category in sorted(stats):
        print(f"\nCategory: {category}")
        per_sensor = stats[category]

        summary[category] = {
            "per_sensor": {},
            "overall": {}
        }

        all_vals_cm = []

        for sensor in sorted(per_sensor):
            vals_m = np.array(per_sensor[sensor])
            vals_cm = vals_m * 100.0

            mean_cm = vals_cm.mean()
            std_cm = vals_cm.std()

            summary[category]["per_sensor"][sensor] = {
                "mean_cm": float(mean_cm),
                "std_cm": float(std_cm),
                "n": int(vals_cm.size),
            }

            all_vals_cm.extend(vals_cm.tolist())

            print(
                f"  Sensor {sensor:2d} | "
                f"mean {mean_cm:.2f} ± {std_cm:.2f} cm "
                f"(n={vals_cm.size})"
            )

        all_vals_cm = np.array(all_vals_cm)

        summary[category]["overall"] = {
            "mean_cm": float(all_vals_cm.mean()),
            "std_cm": float(all_vals_cm.std()),
            "n": int(all_vals_cm.size),
        }

        print(
            f"  Overall        | "
            f"mean {all_vals_cm.mean():.2f} ± {all_vals_cm.std():.2f} cm "
            f"(n={all_vals_cm.size})"
        )

    return summary

def plot_sensor_ori_axis_visualization():
    """
    Display SENSOR axis and OPTITRACK rigid body axis in one 3D plot.
    Both show X/Y/Z arrows colored R/G/B. 
    Optitrack axes are offset for comparison (side-by-side in same space).
    Created with the nice help of ChatGPT :)
    """

    from mpl_toolkits.mplot3d import Axes3D

    # --- Axes definitions ---

    optitrack_axes = {
        "X": np.array([1, 0, 0]),
        "Y": np.array([0, 1, 0]),
        "Z": np.array([0, 0, 1]),
    }

    sensor_axis = {
        "X": np.array([0, -1, 0]),  # X points down
        "Y": np.array([1,  0, 0]),  # Y points right
        "Z": np.array([0,  0, 1]),  # Z up (unchanged)
    }

    # VIS frame = OPTITRACK rotated -90° about X (clockwise, right-hand rule)
    vis_axes = {
        "X": np.array([1, 0, 0]),
        "Y": np.array([0, 0, 1]),
        "Z": np.array([0, -1, 0]),
    }

    # Offset distance between arrows
    offset = np.array([2.2, 0.0, 0.0])
    offset_rot = np.array([-2.2, 0.0, 0.0])

    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')

    label_scale = 1.35  # push axis labels further away from arrows

    # ----------------------------------------------------------
    for label, vec in optitrack_axes.items():
        ax.quiver(0,0,0.1, vec[0],vec[1],vec[2],
                  length=1, color='b', linewidth=3)
        ax.text(vec[0]*label_scale, vec[1]*label_scale, vec[2]*label_scale + 0.1,
                label, fontsize=12, color='b')

    for label, vec in sensor_axis.items():
        ax.quiver(offset[0],offset[1],offset[2] + 0.1, 
                  vec[0],vec[1],vec[2],
                  length=1, color='r', linewidth=2.2)
        ax.text(offset[0] + vec[0]*label_scale,
                offset[1] + vec[1]*label_scale,
                offset[2] + vec[2]*label_scale + 0.1,
                label, fontsize=12, color='r')

    for label, vec in vis_axes.items():
        ax.quiver(offset_rot[0], offset_rot[1], offset_rot[2] + 0.1,
                  vec[0], vec[1], vec[2],
                  length=1, color='g', linewidth=2.2)
        ax.text(offset_rot[0] + vec[0]*label_scale,
                offset_rot[1] + vec[1]*label_scale,
                offset_rot[2] + vec[2]*label_scale + 0.1,
                label, fontsize=12, color='g')

    # --- enforce equal data extents to avoid axis squishing ---
    ax.set_xlim([-0.5, 4.8])
    ax.set_ylim([-1.2, 1.2])
    ax.set_zlim([-0.5, 1.2])
    x_center = 0.5 * (ax.get_xlim()[0] + ax.get_xlim()[1])
    y_center = 0.5 * (ax.get_ylim()[0] + ax.get_ylim()[1])
    z_center = 0.5 * (ax.get_zlim()[0] + ax.get_zlim()[1])
    max_range = max(
        ax.get_xlim()[1] - ax.get_xlim()[0],
        ax.get_ylim()[1] - ax.get_ylim()[0],
        ax.get_zlim()[1] - ax.get_zlim()[0],
    ) / 2
    ax.set_xlim(x_center - max_range, x_center + max_range)
    ax.set_ylim(y_center - max_range, y_center + max_range)
    ax.set_zlim(z_center - max_range, z_center + max_range)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()                # removes boxes, ticks, axes clutter
    ax.view_init(elev=25, azim=35)   # good perspective
    # Optional: remove perspective distortion for thesis-grade visuals
    ax.set_proj_type('ortho')

    # --- Ground rectangle (transparent black) under the coordinate frames ---
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    rect = np.array([
        [-0.5, -0.5, 0],
        [ 0.5, -0.5, 0],
        [ 0.5,  0.5, 0],
        [-0.5,  0.5, 0]
    ])

    # Left box under sensor
    poly_left = Poly3DCollection([rect], facecolors=(0,0,0,0.18), edgecolors=(0,0,0,0.9), linewidths=1.2)
    ax.add_collection3d(poly_left)

    # Right box under optitrack (shifted by offset in x)
    rect_right = rect + np.array([offset[0], offset[1], 0])
    poly_right = Poly3DCollection([rect_right], facecolors=(0,0,0,0.18), edgecolors=(0,0,0,0.9), linewidths=1.2)
    ax.add_collection3d(poly_right)

    # Third box under rotated optitrack (shifted by offset_rot in x)
    rect_rot = rect + np.array([offset_rot[0], offset_rot[1], 0])
    poly_rot = Poly3DCollection(
        [rect_rot],
        facecolors=(0,0,0,0.18),
        edgecolors=(0,0,0,0.9),
        linewidths=1.2
    )
    ax.add_collection3d(poly_rot)

    # --- Black arrow only for SENSOR frame (red) ---
    dir_vec = np.array([0, -1, 0])
    z_offset = 0.01

    arrow_sensor = np.array([offset[0], -0.5, z_offset])
    ax.quiver(
        arrow_sensor[0], arrow_sensor[1], arrow_sensor[2],
        dir_vec[0]*0.8, dir_vec[1]*0.8, dir_vec[2]*0.0,
        color='black', linewidth=3
    )


    plt.tight_layout()

    # Save
    fig_dir = general_stats_dir
    os.makedirs(fig_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(fig_dir, f"axis_compare_{timestamp}.png")

    plt.savefig(out, dpi=450, transparent=True, bbox_inches='tight')
    plt.show()
    plt.close()

    print(f"Saved visualization -> {out}")

def get_valid_subjects(raw_dir, processed_dir, infos_df):
    """
    Return a list of subject identifiers that are present in:
    1) raw_dir subfolders
    2) processed_dir subfolders
    3) infos_df['person1'] column
    """
    # --- Subjects from directory structures (keep deterministic order for printing/debugging) ---
    raw_subjects_list = sorted([
        d for d in os.listdir(raw_dir)
        if os.path.isdir(os.path.join(raw_dir, d))
    ])
    processed_subjects_list = sorted([
        d for d in os.listdir(processed_dir)
        if os.path.isdir(os.path.join(processed_dir, d))
    ])

    # --- Subjects from info CSV (sorted list for stable comparison/printing) ---
    if "person1" not in infos_df.columns:
        raise ValueError("infos_df must contain a 'person1' column")

    info_subjects_list = sorted(
        infos_df["person1"]
        .dropna()
        .astype(str)
        .str.replace(r"\s+", "", regex=True)
        .unique()
        .tolist()
    )

    # Convert to sets ONLY for membership / intersection (order is handled by sorting the result)
    raw_subjects = set(raw_subjects_list)
    processed_subjects = set(processed_subjects_list)
    info_subjects = set(info_subjects_list)

    # --- Intersection: must exist in all three ---
    valid_subjects = sorted(
        raw_subjects & processed_subjects & info_subjects
    )

    print(f"Valid subjects ({len(valid_subjects)}): {valid_subjects}")
    return valid_subjects


def get_imu_sampling_stats(valid_sequences, raw_dir):
    """
    Aggregate IMU sampling statistics over all valid sequences.

    For each sequence folder in raw_dir, this function loads
    imu_processing_statistics.csv and ALWAYS takes only the LAST
    occurrence per device (since entries are appended on each run).

    Computes:
      - mean initial_avg_frequency per device (averaged over sequences)
      - mean initial_max_interval over all devices and sequences
      - fraction inserted_samples / total_samples (global)

    Prints a concise summary and returns a dict with the results.
    """

    per_device_freq = {}   # device -> list of avg frequencies
    all_max_intervals = [] # list of initial_max_interval
    inserted_sum = 0
    total_sum = 0

    for seq in valid_sequences:
        seq_dir = os.path.join(raw_dir, seq)
        csv_path = os.path.join(seq_dir, "imu_processing_statistics.csv")

        if not os.path.exists(csv_path):
            print(f"[WARN] Missing imu stats for {seq}")
            continue

        df = pd.read_csv(csv_path)

        if df.empty:
            print(f"[WARN] Empty imu stats for {seq}")
            continue

        # --- Take LAST entry per device (rows are appended over runs) ---
        df_last = (
            df.groupby("device", as_index=False)
              .tail(1)
              .reset_index(drop=True)
        )

        for _, row in df_last.iterrows():
            dev = int(row["device"])

            # mean initial avg frequency per device
            per_device_freq.setdefault(dev, []).append(
                float(row["initial_avg_frequency"])
            )

            # collect max interval (sending gap)
            all_max_intervals.append(float(row["initial_max_interval"]))

            # inserted vs total samples (global)
            inserted_sum += float(row["inserted_samples"])
            total_sum += float(row["total_samples"])

    if not per_device_freq:
        raise RuntimeError("No IMU sampling statistics could be collected.")

    # --- Aggregate statistics ---
    mean_freq_per_device = {
        dev: float(np.mean(vals))
        for dev, vals in sorted(per_device_freq.items())
    }

    # --- Overall mean initial average frequency (all devices & sequences) ---
    all_freq_values = [v for vals in per_device_freq.values() for v in vals]
    overall_mean_freq = float(np.mean(all_freq_values))
    overall_std_freq = float(np.std(all_freq_values))

    max_interval_stats = {
        "min": float(np.min(all_max_intervals)),
        "max": float(np.max(all_max_intervals)),
        "mean": float(np.mean(all_max_intervals)),
        "std": float(np.std(all_max_intervals)),
    }

    inserted_fraction = inserted_sum / total_sum if total_sum > 0 else 0.0

    # --- Pretty print ---
    print("\n=== IMU Sampling Statistics ===")

    print("\nMean initial average frequency per device [Hz]:")
    for dev, val in mean_freq_per_device.items():
        print(f"  Device {dev}: {val:.2f} Hz")

    print(f"\nOverall mean initial average frequency [Hz]: {overall_mean_freq:.2f}")
    print(f"Overall std  initial average frequency [Hz]: {overall_std_freq:.2f}")

    print("\nInitial max interval (sending gap) over all devices/sequences [s]:")
    for k, v in max_interval_stats.items():
        print(f"  {k}: {v:.4f}")

    print(f"\nInserted / Total samples fraction: {inserted_fraction:.4f}")

    return {
        "mean_freq_per_device": mean_freq_per_device,
        "overall_mean_freq": overall_mean_freq,
        "overall_std_freq": overall_std_freq,
        "max_interval_stats": max_interval_stats,
        "inserted_fraction": inserted_fraction,
    }

def get_uwb_rmse_stats_and_plot(valid_sequences, raw_dir, save_dir):
    """
    Aggregate UWB RMSE statistics over all valid sequences and plot them.

    For each sequence folder in raw_dir, this function loads
    processing_analysis_uwb.csv and extracts the RMSE per endpoint.

    Plot:
      - x-axis: endpoint id
      - y-axis: RMSE [m]
      - black dots: per-sequence RMSEs
      - red 'x': mean RMSE per endpoint
      - red error bar: +- std per endpoint
    """
    # For 12 devices
    # accepted_endpoints = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 110, 111, 
    #                                23, 24, 25, 26, 27, 28, 29, 210, 211, 34, 35, 36, 37, 38, 39, 310, 311, 
    #                                45, 46, 47, 48, 49, 410, 411, 56, 57, 58, 59, 510, 511, 67, 68, 69, 610, 611, 
    #                                78, 79, 710, 711, 89, 810, 811, 910, 911, 1011]

    # For 10 devices
    accepted_endpoints = [1, 2, 3, 4, 5, 6, 7, 8, 9,
                          12, 13, 14, 15, 16, 17, 18, 19,
                          23, 24, 25, 26, 27, 28, 29,
                          34, 35, 36, 37, 38, 39,
                          45, 46, 47, 48, 49, 
                          56, 57, 58, 59,
                          67, 68, 69,
                          78, 79,
                          89]
    
    # for 6 devices
    # accepted_endpoints =    [1, 2, 3, 4, 5, 
    #                         12, 13, 14, 15,
    #                         23, 24, 25,
    #                         34, 35,
    #                         45]
    
    combine = [
        [12], # wrists-wrists
        [1,2], # root-wrists
        [13,23], # head-wrists

        [4,5], # root-knees
        [0,3], # root-head
        [14,15,24,25], # knees-wrists
        [34,35], # head-knees
        [45], # knees-knees 

        # for > 6 devices
        [6,7], # root-uarms
        [16,17,26,27], # uarms-wrists
        [36,37], # head-uarms
        [67], # uarms-uarms

        # for > 8 devices
        [8,9], # root-ulegs
        [18,19,28,29], # ulegs-wrists
        [38,39], # head-ulegs
        [89], # ulegs-ulegs

        [48, 58, 49, 59], # ulegs-knees
        [68, 69, 58, 59], # uarms-ulegs 
    ]

    descriptors = [
        "wrists-wrists",
        "root-wrists",
        "head-wrists",

        "root-knees",
        "root-head",
        "knees-wrists",
        "head-knees",
        "knees-knees",

        "root-uarms",
        "uarms-wrists",
        "head-uarms",
        "uarms-uarms",

        "root-ulegs",
        "ulegs-wrists",
        "head-ulegs",
        "ulegs-ulegs",

        "ulegs-knees",
        "uarms-ulegs",
    ]
    
    # ensure integer endpoint ids
    # (applied after reading each CSV)
    import matplotlib.pyplot as plt
    from datetime import datetime

    # endpoint -> list of rmse values (one per sequence)
    rmse_per_endpoint = {}

    for seq in valid_sequences:
        seq_dir = os.path.join(raw_dir, seq)
        csv_path = os.path.join(seq_dir, "processing_analysis_uwb.csv")

        if not os.path.exists(csv_path):
            print(f"[WARN] Missing UWB stats for {seq}")
            continue

        df = pd.read_csv(csv_path)

        if df.empty:
            print(f"[WARN] Empty UWB stats for {seq}")
            continue

        # Expect at least: endpoint, rmse
        if "endpoints" not in df.columns or "rmse" not in df.columns:
            print(f"[WARN] CSV format unexpected in {seq}")
            continue

        # ensure integer endpoint ids
        df["endpoints"] = df["endpoints"].astype(int)

        # keep only accepted endpoints
        df = df[df["endpoints"].isin(accepted_endpoints)]

        for _, row in df.iterrows():
            ep = int(row["endpoints"])
            rmse = row["rmse"]

            # drop NaN / invalid RMSE values
            if not np.isfinite(rmse):
                continue

            rmse_per_endpoint.setdefault(ep, []).append(float(rmse))

    # --- DEBUG: RMSE availability per endpoint ---
    print("\n=== DEBUG: RMSE per endpoint (after NaN filtering) ===")
    for ep in sorted(rmse_per_endpoint):
        vals = rmse_per_endpoint[ep]
        print(f"endpoint {ep:>3d} | n={len(vals):3d} | mean={np.mean(vals):.4f}")

    if not rmse_per_endpoint:
        raise RuntimeError("No UWB RMSE data could be collected.")

    # --- Combine endpoints according to semantic groups ---
    combined_rmse = {}  # descriptor -> list of rmse values

    for group, desc in zip(combine, descriptors):
        vals = []
        for ep in group:
            if ep in rmse_per_endpoint:
                vals.extend(rmse_per_endpoint[ep])
        if len(vals) == 0:
            print(f"[WARN] No RMSE values found for group '{desc}' with endpoints {group}")
            continue
        combined_rmse[desc] = np.array(vals)

    if not combined_rmse:
        raise RuntimeError("No combined UWB RMSE data could be computed.")

    # --- DEBUG: inspect combined RMSE groups ---
    print("\n=== DEBUG: Combined UWB RMSE groups ===")
    for desc, vals in combined_rmse.items():
        print(
            f"{desc:>14s} | n={len(vals):3d} | "
            f"mean={np.mean(vals) if len(vals) > 0 else np.nan:.4f} | "
            f"std={np.std(vals, ddof=0) if len(vals) > 0 else np.nan:.4f} | "
            f"min={np.min(vals) if len(vals) > 0 else np.nan:.4f} | "
            f"max={np.max(vals) if len(vals) > 0 else np.nan:.4f}"
        )

    # --- Statistics per combined descriptor ---
    labels = list(combined_rmse.keys())
    means = [combined_rmse[k].mean() for k in labels]
    stds  = [combined_rmse[k].std(ddof=0) for k in labels]  # avoid NaN for single samples

    # --- Plot (boxplots instead of vertical error lines) ---
    plt.figure(figsize=(10, 4.8 * 0.7))

    data = [combined_rmse[k] for k in labels]

    plt.boxplot(
        data,
        positions=np.arange(len(labels)),
        widths=0.55,
        patch_artist=True,
        showfliers=True,
        medianprops=dict(color="red", linewidth=2.5),
        boxprops=dict(facecolor="white", edgecolor="royalblue", linewidth=1.8),
        whiskerprops=dict(color="black", linewidth=1.5),
        capprops=dict(color="black", linewidth=1.5),
        flierprops=dict(
            marker='o',
            markerfacecolor='none',
            markeredgecolor='black',
            markersize=6,
            alpha=0.9
        ),
    )
    # --- legend handle for median line ---
    from matplotlib.lines import Line2D
    median_handle = Line2D([0], [0], color="red", linewidth=2.5, label="Median")
    from matplotlib.patches import Patch
    iqr_handle = Patch(
        facecolor="white",
        edgecolor="royalblue",
        linewidth=1.8,
        label="IQR (25–75%)"
    )
    whisker_handle = Line2D(
        [0], [0],
        color="black",
        linewidth=1.5,
        label="Whiskers (±1.5×IQR)"
    )

    # --- overlay mean as red X ---
    plt.scatter(
        np.arange(len(labels)),
        [np.mean(v) for v in data],
        color="red",
        marker="x",
        s=90,
        linewidths=2,
        zorder=3,
        label="Mean"
    )

    # pretty x-axis labels (stack descriptor parts vertically)
    pretty_labels = []
    for lab in labels:
        pretty_labels.append(lab.replace("-", "\n"))

    plt.xticks(np.arange(len(pretty_labels)), pretty_labels)
    plt.ylabel("RMSE [m]")
    plt.grid(axis="y", alpha=0.3)
    # plt.title("Inter-sensor UWB Distance RMSE")
    plt.legend(handles=[
        iqr_handle,
        median_handle,
        whisker_handle,
        plt.Line2D([0], [0], marker='x', color='red', linestyle='None',
                   markersize=9, markeredgewidth=2, label='Mean'),
    ], frameon=False)

    # --- Save ---
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(save_dir, f"uwb_rmse_endpoints_{timestamp}.png")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.show()
    plt.close()

    print(f"Saved UWB RMSE plot -> {out_path}")

    return {
        "combined_rmse": combined_rmse,
        "mean_per_group": dict(zip(labels, means)),
        "std_per_group": dict(zip(labels, stds)),
    }

def get_drift_yaw_stats(valid_sequences, results_dir):
    """
    Aggregate drift and yaw/pitch/roll drift statistics over all valid sequences.

    For yaw/pitch/roll:
        - file: yaw_pitch_roll_drift.csv
        - columns: device,yaw_deg_per_min,pitch_deg_per_min,roll_deg_per_min
        - always take the LAST row per device (rows are appended over runs)
        - compute:
            * mean/std per device over all sequences
            * overall mean/std over all devices & sequences

    For drift:
        - files: drift_*.csv (each file = one semantic category)
        - columns: device,drift_deg_per_min
        - same aggregation logic as above, but per category
    """

    import glob
    import numpy as np
    import pandas as pd
    import os

    # ------------------------------------------------------------------
    # YAW / PITCH / ROLL
    # ------------------------------------------------------------------
    ypr_per_device = {}  # device -> dict(yaw=[], pitch=[], roll=[])

    for seq in valid_sequences:
        seq_dir = os.path.join(results_dir, seq)
        csv_path = os.path.join(seq_dir, "yaw_pitch_roll_drift.csv")

        if not os.path.exists(csv_path):
            print(f"[WARN] Missing yaw/pitch/roll drift for {seq}")
            continue

        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        # take LAST row per device
        df_last = (
            df.groupby("device", as_index=False)
                .tail(1)
                .reset_index(drop=True)
        )

        for _, row in df_last.iterrows():
            dev = int(row["device"])
            ypr_per_device.setdefault(
                dev, {"yaw": [], "pitch": [], "roll": []}
            )
            ypr_per_device[dev]["yaw"].append(float(row["yaw_deg_per_min"]))
            ypr_per_device[dev]["pitch"].append(float(row["pitch_deg_per_min"]))
            ypr_per_device[dev]["roll"].append(float(row["roll_deg_per_min"]))

    print("\n=== Yaw / Pitch / Roll Drift Statistics [deg/min] ===")

    ypr_stats_per_device = {}
    all_yaw, all_pitch, all_roll = [], [], []

    for dev in sorted(ypr_per_device):
        yaw_vals = np.array(ypr_per_device[dev]["yaw"])
        pitch_vals = np.array(ypr_per_device[dev]["pitch"])
        roll_vals = np.array(ypr_per_device[dev]["roll"])

        ypr_stats_per_device[dev] = {
            "yaw_mean": yaw_vals.mean(),   "yaw_std": yaw_vals.std(),
            "pitch_mean": pitch_vals.mean(),"pitch_std": pitch_vals.std(),
            "roll_mean": roll_vals.mean(), "roll_std": roll_vals.std(),
        }

        all_yaw.extend(yaw_vals.tolist())
        all_pitch.extend(pitch_vals.tolist())
        all_roll.extend(roll_vals.tolist())

        print(
            f"Device {dev:2d} | "
            f"yaw {yaw_vals.mean():.3f}±{yaw_vals.std():.3f}, "
            f"pitch {pitch_vals.mean():.3f}±{pitch_vals.std():.3f}, "
            f"roll {roll_vals.mean():.3f}±{roll_vals.std():.3f}"
        )

    all_yaw_abs = np.abs(np.array(all_yaw))
    all_pitch_abs = np.abs(np.array(all_pitch))
    all_roll_abs = np.abs(np.array(all_roll))

    overall_ypr = {
        "yaw_mean": float(all_yaw_abs.mean()),
        "yaw_std": float(all_yaw_abs.std()),
        "pitch_mean": float(all_pitch_abs.mean()),
        "pitch_std": float(all_pitch_abs.std()),
        "roll_mean": float(all_roll_abs.mean()),
        "roll_std": float(all_roll_abs.std()),
    }

    print("\nOverall (all devices & sequences):")
    print(
        f"yaw {overall_ypr['yaw_mean']:.3f}±{overall_ypr['yaw_std']:.3f}, "
        f"pitch {overall_ypr['pitch_mean']:.3f}±{overall_ypr['pitch_std']:.3f}, "
        f"roll {overall_ypr['roll_mean']:.3f}±{overall_ypr['roll_std']:.3f}"
    )

    # ------------------------------------------------------------------
    # DRIFT (per category)
    # ------------------------------------------------------------------
    # category -> sequence -> device -> drift value
    drift_table = {}
    drift_stats = {}  # category -> device -> list of (value, sequence)

    for seq in valid_sequences:
        seq_dir = os.path.join(results_dir, seq)
        drift_files = glob.glob(os.path.join(seq_dir, "drift_*.csv"))

        for path in drift_files:
            category = os.path.basename(path).replace("drift_", "").replace(".csv", "")
            df = pd.read_csv(path)
            if df.empty:
                continue

            df_last = (
                df.groupby("device", as_index=False)
                    .tail(1)
                    .reset_index(drop=True)
            )

            drift_stats.setdefault(category, {})
            drift_table.setdefault(category, {})
            drift_table[category].setdefault(seq, {})

            for _, row in df_last.iterrows():
                dev = int(row["device"])
                val = float(row["drift_deg_per_min"])

                # aggregated stats
                drift_stats[category].setdefault(dev, [])
                drift_stats[category][dev].append((val, seq))

                # full table
                drift_table[category][seq][dev] = val

    print("\n=== Orientation Drift Statistics [deg/min] ===")

    drift_summary = {}

    for category in sorted(drift_stats):
        print(f"\nCategory: {category}")
        per_dev = drift_stats[category]

        all_vals = []
        all_vals_with_seq = []

        drift_summary[category] = {}

        for dev in sorted(per_dev):
            vals = np.array([v for v, _ in per_dev[dev]])
            seqs = [s for _, s in per_dev[dev]]

            min_idx = int(np.argmin(vals))
            max_idx = int(np.argmax(vals))

            drift_summary[category][dev] = {
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "min": float(vals[min_idx]),
                "min_seq": seqs[min_idx],
                "max": float(vals[max_idx]),
                "max_seq": seqs[max_idx],
            }

            all_vals.extend(vals.tolist())
            all_vals_with_seq.extend(list(zip(vals.tolist(), seqs)))

            print(
                f"  Device {dev:2d} | "
                f"mean {vals.mean():.3f} ± {vals.std():.3f} | "
                f"min {vals[min_idx]:.3f} ({seqs[min_idx]}) | "
                f"max {vals[max_idx]:.3f} ({seqs[max_idx]})"
            )

        all_vals_arr = np.array(all_vals)
        min_all_idx = int(np.argmin(all_vals_arr))
        max_all_idx = int(np.argmax(all_vals_arr))

        drift_summary[category]["overall"] = {
            "mean": float(all_vals_arr.mean()),
            "std": float(all_vals_arr.std()),
            "min": float(all_vals_arr[min_all_idx]),
            "min_seq": all_vals_with_seq[min_all_idx][1],
            "max": float(all_vals_arr[max_all_idx]),
            "max_seq": all_vals_with_seq[max_all_idx][1],
        }

        print(
            f"  Overall        | "
            f"mean {all_vals_arr.mean():.3f} ± {all_vals_arr.std():.3f} | "
            f"min {all_vals_arr[min_all_idx]:.3f} ({all_vals_with_seq[min_all_idx][1]}) | "
            f"max {all_vals_arr[max_all_idx]:.3f} ({all_vals_with_seq[max_all_idx][1]})"
        )

    # ------------------------------------------------------------------
    # FULL DRIFT TABLES (per category)
    # ------------------------------------------------------------------
    print("\n=== FULL DRIFT TABLES PER CATEGORY [deg/min] ===")
    print("Rows = sequences, Columns = devices")

    for category in sorted(drift_table.keys()):
        print(f"\n--- Category: {category} ---")

        # collect all devices appearing in this category
        devices = sorted({
            dev
            for seq_vals in drift_table[category].values()
            for dev in seq_vals.keys()
        })

        # header
        header = ["sequence"] + [f"D{dev}" for dev in devices]
        print("\t".join(header))

        # rows
        for seq in sorted(valid_sequences):
            seq_data = drift_table[category].get(seq, {})
            row = [seq]
            for dev in devices:
                val = seq_data.get(dev, np.nan)
                row.append(f"{val:.3f}" if np.isfinite(val) else "")
            print("\t".join(row))

    return {
        "yaw_pitch_roll_per_device": ypr_stats_per_device,
        "yaw_pitch_roll_overall": overall_ypr,
        "drift": drift_summary,
    }


def get_jitter(valid_sequences, results_dir):
    """
    Aggregate jitter statistics over all valid sequences.
    For each sequence in valid_sequences, looks for:
        - 'jitter_raw.csv' (column: 'jitter_km_s3')
        - 'jitter_optimized.csv' (column: 'jitter_km_s3')
    Collects all finite values and computes mean/std for both.
    Prints a summary and returns a statistics dictionary.
    """
    all_jitter_raw = []
    all_jitter_opt = []

    for seq in valid_sequences:
        seq_dir = os.path.join(results_dir, seq)
        files = [
            ("jitter_raw.csv", all_jitter_raw, "raw"),
            ("jitter_optimized.csv", all_jitter_opt, "optimized"),
        ]
        for fname, collect_list, label in files:
            fpath = os.path.join(seq_dir, fname)
            if not os.path.exists(fpath):
                print(f"[WARN] Missing {fname} for {seq}")
                continue
            df = pd.read_csv(fpath)
            if "jitter_km_s3" not in df.columns:
                print(f"[WARN] 'jitter_km_s3' column missing in {fname} for {seq}")
                continue
            vals = df["jitter_km_s3"].values
            finite_vals = vals[np.isfinite(vals)]
            if finite_vals.size > 0:
                collect_list.extend(finite_vals.tolist())

    arr_raw = np.array(all_jitter_raw)
    arr_opt = np.array(all_jitter_opt)

    mean_raw = arr_raw.mean() if arr_raw.size > 0 else float('nan')
    std_raw = arr_raw.std() if arr_raw.size > 0 else float('nan')
    mean_opt = arr_opt.mean() if arr_opt.size > 0 else float('nan')
    std_opt = arr_opt.std() if arr_opt.size > 0 else float('nan')

    print("\n=== Jitter Statistics [km/s^3] ===")
    print(f"Raw        | mean {mean_raw:.4f} ± {std_raw:.4f}")
    print(f"Optimized  | mean {mean_opt:.4f} ± {std_opt:.4f}")

    return {
        "raw": {"mean": mean_raw, "std": std_raw, "n": int(arr_raw.size)},
        "optimized": {"mean": mean_opt, "std": std_opt, "n": int(arr_opt.size)},
    }

def get_overall_runtime(valid_sequences, infos_df):
    """
    Compute runtime statistics based on infos.csv.

    Note:
        final_length and back_manual_cutoff are given in frames at 60 FPS (not minutes).

    Runtime per sequence [minutes]:
        (final_length - manual_cutoff) / 60.0 / 60.0
        (frames → seconds → minutes)

    where:
        manual_cutoff = back_manual_cutoff if back_manual_cutoff > 0 else 0

    Only sequences in valid_sequences are considered.

    Prints:
        - runtime per sequence
        - overall runtime of the dataset

    Returns:
        dict with per-sequence runtimes and total runtime.
    """

    runtimes = {}

    for seq in valid_sequences:
        row = infos_df[infos_df["take"].astype(str).str.strip() == str(seq)]

        if row.empty:
            print(f"[WARN] No infos entry found for sequence {seq}")
            continue

        row = row.iloc[0]

        final_length = float(row["final_length"])
        back_cutoff = float(row.get("back_manual_cutoff", 0))
        manual_cutoff = back_cutoff if back_cutoff > 0 else 0.0

        runtime_frames = final_length - manual_cutoff
        runtime_seconds = runtime_frames / 60.0  # 60 FPS
        runtime_minutes = runtime_seconds / 60.0

        runtimes[seq] = runtime_minutes

    if not runtimes:
        raise RuntimeError("No runtime statistics could be computed.")

    total_runtime = sum(runtimes.values())
    avg_runtime = total_runtime / len(runtimes)

    print("\n=== Runtime per sequence [min:sec] ===")
    for seq, rt in runtimes.items():
        minutes = int(rt)
        seconds = int(round((rt - minutes) * 60))
        print(f"{seq:>6s} | {minutes:02d}:{seconds:02d}")

    print("\n=== Overall runtime ===")
    total_minutes = int(total_runtime)
    total_seconds = int(round((total_runtime - total_minutes) * 60))

    total_hours = total_minutes // 60
    rem_minutes = total_minutes % 60

    print(
        f"Total dataset runtime: "
        f"{total_hours:d}:{rem_minutes:02d}:{total_seconds:02d} (hh:mm:ss) "
        f"= {total_runtime/60.0:.2f} h"
    )

    avg_minutes = int(avg_runtime)
    avg_seconds = int(round((avg_runtime - avg_minutes) * 60))

    print(
        f"Average runtime per sequence: "
        f"{avg_minutes:02d}:{avg_seconds:02d} (mm:ss)"
    )

    return {
        "per_sequence_minutes": runtimes,
        "total_minutes": total_runtime,
        "avg_minutes_per_sequence": avg_runtime,
    }

def get_acc_errors(valid_sequences, results_dir):
    """
    Aggregate acceleration error statistics over all valid sequences.

    Each sequence folder may contain multiple CSV files named:
        acc_<name1>_<name2>.csv

    These files represent different semantic categories
    (e.g. optitrack-synth, sensor-rotated-raw, gt-rotated-raw).

    CSV header:
        sensor,
        rmse_acc_magnitude,
        mean_acc_angle_deg,
        dir_rmse,
        mean_cosine_similarity

    Important:
        - Rows are appended over multiple runs
        - ALWAYS take the LAST row per sensor per file

    For each category, compute:
        1) Per-sensor statistics over all sequences:
            - mean/std of rmse_acc_magnitude
            - mean/std of dir_rmse
            - mean cosine similarity (average over sequences)
            - mean/std of mean_acc_angle_deg
        2) Overall statistics (all sensors & sequences):
            - mean/std of rmse_acc_magnitude
            - mean/std of dir_rmse
            - mean cosine similarity (global mean)
            - mean/std of mean_acc_angle_deg
    """

    import glob
    import numpy as np
    import pandas as pd
    import os

    # category -> sensor -> lists of values
    stats = {}

    for seq in valid_sequences:
        seq_dir = os.path.join(results_dir, seq)
        acc_files = glob.glob(os.path.join(seq_dir, "acc_*.csv"))

        if not acc_files:
            print(f"[WARN] No acceleration error files for {seq}")
            continue

        for path in acc_files:
            category = os.path.basename(path).replace("acc_", "").replace(".csv", "")

            df = pd.read_csv(path)
            if df.empty:
                continue

            # take LAST row per sensor (rows appended over runs)
            df_last = (
                df.groupby("sensor", as_index=False)
                  .tail(1)
                  .reset_index(drop=True)
            )

            stats.setdefault(category, {})

            for _, row in df_last.iterrows():
                sensor = int(row["sensor"])

                stats[category].setdefault(sensor, {
                    "rmse": [],
                    "dir_rmse": [],
                    "angle_deg": [],
                    "cos_sim": [],
                })

                if np.isfinite(row["rmse_acc_magnitude"]):
                    stats[category][sensor]["rmse"].append(
                        float(row["rmse_acc_magnitude"])
                    )

                if np.isfinite(row["dir_rmse"]):
                    stats[category][sensor]["dir_rmse"].append(
                        float(row["dir_rmse"])
                    )

                if np.isfinite(row["mean_acc_angle_deg"]):
                    stats[category][sensor]["angle_deg"].append(
                        float(row["mean_acc_angle_deg"])
                    )

                if np.isfinite(row["mean_cosine_similarity"]):
                    stats[category][sensor]["cos_sim"].append(
                        float(row["mean_cosine_similarity"])
                    )

    if not stats:
        raise RuntimeError("No acceleration error statistics could be collected.")

    # ------------------------------------------------------------------
    # Print & aggregate statistics
    # ------------------------------------------------------------------
    summary = {}

    print("\n=== Acceleration Error Statistics ===")

    for category in sorted(stats):
        print(f"\nCategory: {category}")
        per_sensor = stats[category]

        summary[category] = {
            "per_sensor": {},
            "overall": {}
        }

        all_rmse = []
        all_dir_rmse = []
        all_angles = []
        all_cos = []

        for sensor in sorted(per_sensor):
            rmse_vals = np.array(per_sensor[sensor]["rmse"])
            dir_vals  = np.array(per_sensor[sensor]["dir_rmse"])
            ang_vals  = np.array(per_sensor[sensor]["angle_deg"])
            cos_vals  = np.array(per_sensor[sensor]["cos_sim"])

            summary[category]["per_sensor"][sensor] = {
                "rmse_mean": rmse_vals.mean() if rmse_vals.size else np.nan,
                "rmse_std":  rmse_vals.std()  if rmse_vals.size else np.nan,
                "dir_rmse_mean": dir_vals.mean() if dir_vals.size else np.nan,
                "dir_rmse_std":  dir_vals.std()  if dir_vals.size else np.nan,
                "angle_mean_deg": ang_vals.mean() if ang_vals.size else np.nan,
                "angle_std_deg":  ang_vals.std()  if ang_vals.size else np.nan,
                "cosine_similarity_mean": cos_vals.mean() if cos_vals.size else np.nan,
            }

            all_rmse.extend(rmse_vals.tolist())
            all_dir_rmse.extend(dir_vals.tolist())
            all_angles.extend(ang_vals.tolist())
            all_cos.extend(cos_vals.tolist())

            print(
                f"  Sensor {sensor:2d} | "
                f"RMSE {rmse_vals.mean():.4f}±{rmse_vals.std():.4f}, "
                f"DirRMSE {dir_vals.mean():.4f}±{dir_vals.std():.4f}, "
                f"Angle {ang_vals.mean():.2f}±{ang_vals.std():.2f} deg, "
                f"CosSim {cos_vals.mean():.4f}"
            )

        # overall stats (all sensors & sequences)
        all_rmse = np.array(all_rmse)
        all_dir_rmse = np.array(all_dir_rmse)
        all_angles = np.array(all_angles)
        all_cos = np.array(all_cos)

        summary[category]["overall"] = {
            "rmse_mean": float(all_rmse.mean()) if all_rmse.size else np.nan,
            "rmse_std":  float(all_rmse.std())  if all_rmse.size else np.nan,
            "dir_rmse_mean": float(all_dir_rmse.mean()) if all_dir_rmse.size else np.nan,
            "dir_rmse_std":  float(all_dir_rmse.std())  if all_dir_rmse.size else np.nan,
            "angle_mean_deg": float(all_angles.mean()) if all_angles.size else np.nan,
            "angle_std_deg":  float(all_angles.std())  if all_angles.size else np.nan,
            "cosine_similarity_mean": float(all_cos.mean()) if all_cos.size else np.nan,
        }

        print(
            f"  Overall        | "
            f"RMSE {summary[category]['overall']['rmse_mean']:.4f}±{summary[category]['overall']['rmse_std']:.4f}, "
            f"DirRMSE {summary[category]['overall']['dir_rmse_mean']:.4f}±{summary[category]['overall']['dir_rmse_std']:.4f}, "
            f"Angle {summary[category]['overall']['angle_mean_deg']:.2f}±{summary[category]['overall']['angle_std_deg']:.2f} deg, "
            f"CosSim {summary[category]['overall']['cosine_similarity_mean']:.4f}"
        )

    return summary


# ------------------------------------------------------------------
# Orientation error statistics aggregation
# ------------------------------------------------------------------
def get_ori_stats(valid_sequences, results_dir):
    """
    Aggregate orientation error statistics over all valid sequences.

    Files:
        ori_error_<name1>_<name2>.csv

    CSV header:
        time,sensor,error_deg

    Notes:
        - time is in full seconds (1.0, 2.0, ...)
        - CSV rows are appended over runs
        - ALWAYS use the full file content (no first/last frame logic)
        - Aggregate statistics over all sequences

    Computes per category:
        1) Per-sensor mean / std of orientation error
        2) Overall mean / std (all sensors & sequences)
    """

    import glob
    import os
    import numpy as np
    import pandas as pd

    # category -> sensor -> list of errors (global)
    stats = {}

    # category -> sequence -> list of errors (all sensors pooled)
    per_seq_stats = {}

    for seq in valid_sequences:
        seq_dir = os.path.join(results_dir, seq)
        ori_files = glob.glob(os.path.join(seq_dir, "ori_error_*.csv"))

        if not ori_files:
            print(f"[WARN] No orientation error files for {seq}")
            continue

        for path in ori_files:
            category = os.path.basename(path).replace("ori_error_", "").replace(".csv", "")
            df = pd.read_csv(path)

            if df.empty:
                continue

            # basic sanity check
            required_cols = {"time", "sensor", "error_deg"}
            if not required_cols.issubset(df.columns):
                print(f"[WARN] Unexpected CSV format in {path}")
                continue

            stats.setdefault(category, {})
            per_seq_stats.setdefault(category, {})
            per_seq_stats[category].setdefault(seq, [])

            for _, row in df.iterrows():
                sensor = int(row["sensor"])
                err = float(row["error_deg"])

                if not np.isfinite(err):
                    continue

                # global per-sensor stats
                stats[category].setdefault(sensor, []).append(err)

                # per-sequence pooled stats (all sensors)
                per_seq_stats[category][seq].append(err)

    if not stats:
        raise RuntimeError("No orientation error statistics could be collected.")

    # ------------------------------------------------------------------
    # Print & aggregate statistics
    # ------------------------------------------------------------------
    summary = {}

    print("\n=== Orientation Error Statistics [deg] ===")

    for category in sorted(stats):
        print(f"\nCategory: {category}")
        per_sensor = stats[category]

        summary[category] = {
            "per_sensor": {},
            "overall": {}
        }

        all_errors = []

        for sensor in sorted(per_sensor):
            vals = np.array(per_sensor[sensor])

            summary[category]["per_sensor"][sensor] = {
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "n": int(vals.size),
            }

            all_errors.extend(vals.tolist())

            print(
                f"  Sensor {sensor:2d} | "
                f"mean {vals.mean():.3f} ± {vals.std():.3f} "
                f"(n={vals.size})"
            )

        all_errors = np.array(all_errors)

        summary[category]["overall"] = {
            "mean": float(all_errors.mean()),
            "std": float(all_errors.std()),
            "n": int(all_errors.size),
        }

        print(
            f"  Overall        | "
            f"mean {all_errors.mean():.3f} ± {all_errors.std():.3f} "
            f"(n={all_errors.size})"
        )

    # ------------------------------------------------------------------
    # Thesis-ready summary table (one row per category)
    # ------------------------------------------------------------------
    print("\n=== Orientation Error Summary ===")
    print("Category\tMean [deg]\tStd [deg]")

    table_rows = []
    for category in sorted(summary.keys()):
        mean = summary[category]["overall"]["mean"]
        std = summary[category]["overall"]["std"]

        table_rows.append({
            "category": category,
            "mean_deg": mean,
            "std_deg": std,
        })

        print(f"{category}\t{mean:.3f}\t{std:.3f}")

    # also return as DataFrame for easy LaTeX / CSV export
    summary_table_df = pd.DataFrame(table_rows)

    # ------------------------------------------------------------------
    # Per-sequence overall orientation error tables (per category)
    # ------------------------------------------------------------------
    print("\n=== Per-sequence Orientation Error Tables [deg] ===")
    print("Rows = sequences, Columns = overall mean ± std per category")

    for category in sorted(per_seq_stats):
        print(f"\n--- Category: {category} ---")
        print("seq\tmean\tstd")

        for seq in sorted(valid_sequences):
            vals = np.array(per_seq_stats[category].get(seq, []))

            if vals.size == 0:
                print(f"{seq}\t\t\t")
                continue

            mean = vals.mean()
            std = vals.std()

            print(
                f"{seq}\t"
                f"{mean:.3f}\t"
                f"{std:.3f}\t"
            )


    return summary, summary_table_df


# ------------------------------------------------------------------
# Thesis-ready orientation error plot for a single sequence and sensor
# ------------------------------------------------------------------
def get_ori_plot(valid_sequences, results_dir, sequence: str, sensor_id: int):
    """
    Thesis-ready plot of orientation error for ONE sequence and ONE sensor.

    Categories plotted (3 time series):
        1) sensor_optitrack
           -> label: "Sensor and OptiTrack"
        2) sensorvertex_optitrackvertex
           -> label: "Sensor and OptiTrack (Vertex Alignment)"
        3) smpl_optitrackvertex
           -> label: "SMPL Vertex Orientation and OptiTrack (Vertex Alignment)"

    For each category:
        - solid line: per-frame orientation error (heavily smoothed)
        - dotted line: linear least-squares trend (same color)

    X-axis: Time [s]
    Y-axis: Orientation Error [deg]
    """

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # ------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------
    assert sequence in valid_sequences, (
        f"Sequence '{sequence}' not in valid_sequences"
    )

    seq_dir = os.path.join(results_dir, sequence)
    if not os.path.isdir(seq_dir):
        raise FileNotFoundError(f"Results directory not found: {seq_dir}")

    # ------------------------------------------------------------
    # Files and display names
    # ------------------------------------------------------------
    files = {
        "sensor_optitrack": {
            "fname": "ori_error_sensor_optitrack.csv",
            "label": "Sensor-OptiTrack",
        },
        "sensorvertex_optitrackvertex": {
            "fname": "ori_error_sensorvertex_optitrackvertex.csv",
            "label": "Sensor VA-OptiTrack VA",
        },
        "smpl_optitrackvertex": {
            "fname": "ori_error_smpl_optitrackvertex.csv",
            "label": "Vertex-OptiTrack VA",
        },
    }

    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------
    series = {}

    for key, meta in files.items():
        path = os.path.join(seq_dir, meta["fname"])
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing orientation error file: {path}")

        df = pd.read_csv(path)

        required_cols = {"time", "sensor", "error_deg"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"Unexpected CSV format in {path}")

        df_s = df[df["sensor"] == sensor_id].copy()
        if df_s.empty:
            raise RuntimeError(
                f"No data for sensor {sensor_id} in {meta['fname']}"
            )

        df_s = df_s.sort_values("time")

        series[key] = {
            "time": df_s["time"].values,
            "error": df_s["error_deg"].values,
            "label": meta["label"],
        }

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    plt.figure(figsize=(10.5, 3.8))
    plt.rcParams.update({
        "font.size": 18,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "legend.fontsize": 18,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
    })

    for key, data in series.items():
        t = data["time"]
        e = data["error"]

        # heavy smoothing for readability (Gaussian-like via large window)
        if e.size >= 10:
            window = max(9, int(0.06 * e.size))
            kernel = np.ones(window) / window
            smooth_full = np.convolve(e, kernel, mode="same")

            pad = window // 2
            t = t[pad:-pad]
            smooth = smooth_full[pad:-pad]
        else:
            smooth = e

        # main curve (smoothed)
        line, = plt.plot(
            t, smooth,
            linewidth=3.8,
            label=data["label"]
        )

        # linear trend line (least-squares fit)
        if t.size >= 2:
            coeff = np.polyfit(t, smooth, deg=1)
            linear_trend = coeff[0] * t + coeff[1]

            plt.plot(
                t,
                linear_trend,
                linestyle=":",
                linewidth=3.8,
                color=line.get_color()
            )

    # ------------------------------------------------------------
    # Styling 
    # ------------------------------------------------------------
    plt.xlabel("Time [s]", fontsize=20)
    plt.ylabel("Orientation Error [deg]", fontsize=20)
    plt.grid(axis="y", alpha=0.3)
    plt.legend(frameon=False, fontsize=18)
    plt.tight_layout()

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------
    fig_dir = os.path.join(seq_dir, "figs")
    os.makedirs(fig_dir, exist_ok=True)

    out_path = os.path.join(
        fig_dir,
        f"ori_error_timeseries_{sequence}_S{sensor_id}.png"
    )

    plt.savefig(out_path, dpi=300)
    plt.show()
    plt.close()

    print(f"Saved orientation error plot -> {out_path}")


# ------------------------------------------------------------------
# T-pose misalignment statistics aggregation
# ------------------------------------------------------------------
def get_tpose_misalignment_stats(valid_sequences, results_dir):
    """
    Aggregate T-pose misalignment statistics over all valid sequences.

    For each sequence folder, this function looks for CSV files:
        tpose_error_*.csv

    CSV expectations:
        - column 'device'
        - one or more columns containing misalignment angles in degrees
          (the first non-'device' numeric column is used)
        - rows are appended over multiple runs

    Logic:
        - ALWAYS take the LAST row per device per file
        - Aggregate per-device misalignment over all sequences
        - Print:
            * mean misalignment per device [deg]
            * overall mean misalignment over all devices & sequences [deg]
    """

    import os
    import glob
    import numpy as np
    import pandas as pd

    # device -> list of misalignment values over all sequences/files
    per_device_vals = {}

    for seq in valid_sequences:
        seq_dir = os.path.join(results_dir, seq)
        csv_files = glob.glob(os.path.join(seq_dir, "tpose_error_*.csv"))

        if not csv_files:
            print(f"[WARN] No T-pose misalignment files for {seq}")
            continue

        for path in csv_files:
            df = pd.read_csv(path)
            if df.empty:
                continue

            if "sensor" not in df.columns:
                print(f"[WARN] Missing 'sensor' column in {path}")
                continue

            # pick first numeric column that is not 'sensor'
            value_cols = [
                c for c in df.columns
                if c != "sensor" and np.issubdtype(df[c].dtype, np.number)
            ]

            if not value_cols:
                print(f"[WARN] No numeric misalignment column found in {path}")
                continue

            val_col = value_cols[0]

            # take LAST row per device (rows appended over runs)
            df_last = (
                df.groupby("sensor", as_index=False)
                  .tail(1)
                  .reset_index(drop=True)
            )

            for _, row in df_last.iterrows():
                dev = int(row["sensor"])
                val = float(row[val_col])

                if not np.isfinite(val):
                    continue

                per_device_vals.setdefault(dev, []).append(val)

    if not per_device_vals:
        raise RuntimeError("No T-pose misalignment data could be collected.")

    print("\n=== T-pose Misalignment Statistics [deg] ===")

    all_vals = []

    for dev in sorted(per_device_vals):
        vals = np.array(per_device_vals[dev])
        mean_val = vals.mean()
        std_val = vals.std()

        all_vals.extend(vals.tolist())

        print(
            f"Device {dev:2d} | "
            f"mean {mean_val:.3f} ± {std_val:.3f} "
            f"(n={vals.size})"
        )

    all_vals = np.array(all_vals)

    overall_mean = float(all_vals.mean())
    overall_std = float(all_vals.std())

    print("\nOverall (all devices & sequences):")
    print(
        f"mean {overall_mean:.3f} ± {overall_std:.3f} deg "
        f"(n={all_vals.size})"
    )

    return {
        "per_device_mean": {
            dev: float(np.mean(vals)) for dev, vals in per_device_vals.items()
        },
        "overall_mean_deg": overall_mean,
        "overall_std_deg": overall_std,
    }


def get_avg_manual_alignment_offset(valid_sequences, infos_df):
    """
    Compute statistics for manual alignment offsets.

    Uses infos_df directly (already loaded DataFrame).
    Only sequences in valid_sequences are considered.

    Computes:
        - mean(abs(manual_offset))
        - min(manual_offset)
        - max(manual_offset)

    Just prints results.
    """

    # filter infos to valid sequences
    df = infos_df[
        infos_df["take"].astype(str).str.strip().isin(valid_sequences)
    ]

    if "manual_offset" not in df.columns:
        raise ValueError("infos_df must contain column 'manual_offset'")

    offsets = df["manual_offset"].astype(float).dropna().to_numpy()

    if offsets.size == 0:
        print("No manual alignment offsets found.")
        return

    abs_mean = np.mean(np.abs(offsets))
    min_val = np.min(offsets)
    max_val = np.max(offsets)

    print("\n=== Manual Alignment Offset Statistics ===")
    print(f"Mean |offset| : {abs_mean:.2f}")
    print(f"Min offset    : {min_val:.2f}")
    print(f"Max offset    : {max_val:.2f}")

def get_bluetooth_hickups(valid_sequences, raw_dir, general_stats_dir):
    """
    Detect and visualize Bluetooth hiccups based on UWB receive timestamps.

    For each sequence:
        - loads raw_dir/<sequence>/uwb.csv
        - extracts receive timestamps
        - computes inter-arrival time deltas
        - flags delays larger than the expected 50 Hz sampling interval

    Definitions:
        expected_dt = 1 / 50 = 0.02 s
        minor delay  : dt > 1.5 * expected_dt  (~30 ms)
        hiccup       : dt >= 0.10 s            (100 ms)

    Visualization:
        - x-axis: relative time [s]
        - y-axis: sequence index
        - dot per delay event
        - color-coded by severity

    Saves a single overview plot into general_stats_dir.
    """

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from datetime import datetime

    expected_hz = 50.0
    expected_dt = 1.0 / expected_hz

    minor_thresh = 1.5 * expected_dt   # ~30 ms
    hiccup_thresh = 0.10               # 100 ms

    all_events = []  # (rel_time, seq_idx, severity)

    print("\n=== Bluetooth Hiccup Analysis ===")
    print(f"Expected sampling: {expected_hz:.1f} Hz ({expected_dt*1000:.1f} ms)")

    for seq_idx, seq in enumerate(sorted(valid_sequences)):
        csv_path = os.path.join(raw_dir, seq, "uwb.csv")

        if not os.path.exists(csv_path):
            print(f"[WARN] Missing uwb.csv for {seq}")
            continue

        df = pd.read_csv(csv_path)

        # ensure numeric timestamps and drop invalid/header rows
        if "timestamp" not in df.columns:
            raise ValueError(f"'timestamp' column missing in {csv_path}")

        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])

        if df.empty:
            print(f"[WARN] Empty uwb.csv for {seq}")
            continue

        # timestamps as float seconds
        t = df["timestamp"].to_numpy(dtype=float)

        # relative time (start = 0, end = duration)
        t_rel = t - t[0]
        if t_rel[-1] > 0:
            t_rel = t_rel / t_rel[-1]   # normalize to [0, 1]

        # inter-arrival deltas
        dt = np.diff(t)

        n_minor = 0
        n_hiccup = 0

        for i, delta in enumerate(dt):
            if delta > minor_thresh:
                severity = "hiccup" if delta >= hiccup_thresh else "minor"
                all_events.append((t_rel[i + 1], seq_idx, severity))

                if severity == "hiccup":
                    n_hiccup += 1
                else:
                    n_minor += 1

        print(
            f"{seq:>6s} | samples={len(t):6d} | "
            f"minor delays={n_minor:4d} | hiccups={n_hiccup:3d}"
        )

    if not all_events:
        print("\nNo Bluetooth delays detected.")
        return

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    times = np.array([e[0] for e in all_events])
    seq_ids = np.array([e[1] for e in all_events])
    severities = np.array([e[2] for e in all_events])

    # --- temporal density for line-heatmap ---
    n_bins = 80
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    # weight hiccups stronger than minor delays
    weights = np.where(severities == "hiccup", 2.0, 1.0)

    density, _ = np.histogram(times, bins=bins, weights=weights)
    density = density.astype(float)

    # normalize for visualization
    if density.max() > 0:
        density /= density.max()

    # --- smooth density for readability (Gaussian smoothing) ---
    if density.size >= 5:
        sigma = 2.0  # controls smoothness (higher = smoother)
        radius = int(3 * sigma)
        x = np.arange(-radius, radius + 1)
        kernel = np.exp(-(x**2) / (2 * sigma**2))
        kernel /= kernel.sum()
        density = np.convolve(density, kernel, mode="same")

        # re-normalize after smoothing
        if density.max() > 0:
            density /= density.max()

    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    colors = np.where(severities == "hiccup", "red", "orange")
    sizes = np.where(severities == "hiccup", 35, 18)

    fig = plt.figure(figsize=(6, max(1.6, 0.11 * len(valid_sequences))))
    # plt.rcParams.update({
    #     "font.size": 9,
    #     "axes.labelsize": 9,
    #     "xtick.labelsize": 9,
    #     "ytick.labelsize": 9,
    #     "legend.fontsize": 9,
    # })
    gs = fig.add_gridspec(
        nrows=2,
        ncols=1,
        height_ratios=[1.0, 0.18],
        hspace=0.05,
    )

    ax_main = fig.add_subplot(gs[0])
    ax_heat = fig.add_subplot(gs[1], sharex=ax_main)

    ax_main.scatter(
        times,
        seq_ids,
        c=colors,
        s=sizes,
        alpha=0.8,
        linewidths=0,
    )

    ax_main.set_yticks([])
    ax_main.set_ylabel("Sequences")
    ax_main.grid(axis="x", alpha=0.3)
    ax_main.tick_params(axis="x", which="both", labelbottom=False)

    # --- line heatmap (temporal density) ---
    ax_heat.imshow(
        density[np.newaxis, :],
        aspect="auto",
        extent=[0.0, 1.0, 0.0, 1.0],
        cmap="magma",
        interpolation="bilinear",
        alpha=0.85,
    )

    ax_heat.set_yticks([])
    # ax_heat.set_ylabel("Activity", labelpad=10, fontsize=12)
    ax_heat.tick_params(axis="x", labelsize=13)
    # ax_heat.set_xlabel("Relative Time (start → end)")
    # remove top spine to visually attach heatmap to main plot
    ax_heat.spines["top"].set_visible(False)

    # legend (manual, clean)
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="orange", markersize=7,
               label="Minor delay (>30 ms)"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="red", markersize=7,
               label="Hiccup (≥100 ms)"),
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.52),
        ncol=2,
        borderaxespad=0.0,
    )

    fig.tight_layout(rect=[0.02, 0.42, 0.985, 1])
    fig.subplots_adjust(left=0.04, right=0.985)

    os.makedirs(general_stats_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(
        general_stats_dir,
        f"bluetooth_hiccups_{timestamp}.png"
    )

    fig.savefig(out_path, dpi=300)
    plt.show()
    plt.close(fig)

    print(f"\nSaved Bluetooth hiccup plot -> {out_path}")

if __name__ == "__main__":
    info_csv_path = os.path.join(paths.exec_dir, "info.csv")
    shape_csv_path = os.path.join(paths.exec_dir, "shape.csv")
    # load csv
    infos = pd.read_csv(info_csv_path) # columns: take,person1,cut_front,cut_back,opt_front,opt_end,manual_offset,final_length,calib_front,calib_back, back_manual_cutoff
    shapes = pd.read_csv(shape_csv_path) # columns: name,height_cm,weight_kg,Beta,gender

    valid_sequences = get_valid_subjects(paths.imu_uwb_opt_raw_data, paths.imu_uwb_opt_processed_data, infos)
    general_stats_dir = paths.figs_dir

    # --- Thesis figure: axis visualization ---
    # plot_sensor_ori_axis_visualization()

    # --- Orientation error plots for one person ---
    # for s in range(settings.S):
    #     plot_orientation_errors(subject_path=curr_subject_results_path, sensor_id=s)

    # --- Subject & sequence stats ---
    # get_subject_stats(general_stats_dir, valid_sequences, shapes)
    # get_overall_runtime(valid_sequences, infos)
    # get_avg_manual_alignment_offset(valid_sequences, infos)

    # --- sampling stats ---
    # get_imu_sampling_stats(valid_sequences, paths.imu_uwb_opt_raw_data)
    # get_uwb_rmse_stats_and_plot(valid_sequences, paths.imu_uwb_opt_raw_data, general_stats_dir)
    # get_bluetooth_hickups(valid_sequences, paths.imu_uwb_opt_raw_data, general_stats_dir)

    # --- drift and yaw pitch roll ---
    # get_drift_yaw_stats(valid_sequences, paths.results_dir)

    # --- jiter ---
    # get_jitter(valid_sequences, paths.results_dir)

    # --- accelerations ---
    # get_acc_errors(valid_sequences, paths.results_dir)

    # --- orientation errors ---
    # get_ori_stats(valid_sequences, paths.results_dir)
    get_ori_plot(valid_sequences, paths.results_dir, sequence='RA01', sensor_id=1)

    # --- tpose / misalignment ---
    # get_tpose_misalignment_stats(valid_sequences, paths.results_dir)

    # --- position errors ---
    # get_pos_error(valid_sequences, paths.results_dir)    
