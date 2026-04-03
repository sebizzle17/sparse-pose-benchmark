import argparse
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import RANSACRegressor
from sklearn.metrics import mean_squared_error
from scipy import signal


def extract_date_from_directory(directory):
    """
    Extract date from directory path in the format xxxxx_YYYY_MM_DD_xxx
    """
    match = re.search(r'(\d{4}_\d{2}_\d{2})', directory)
    if match:
        return match.group(1)
    else:
        return "unknown_date"

def apply_butterworth_filter(data, cutoff=5, order=4, fs=40):
    """
    Apply a Butterworth low-pass filter to the data.
    
    :param data: DataFrame containing 'timestamp' and 'distance' columns
    :param cutoff: Cutoff frequency of the filter in Hz
    :param order: Order of the filter
    :param fs: Sampling frequency in Hz (assumed to be 100 Hz)
    :return: Filtered distance data
    """
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    filtered_distance = signal.filtfilt(b, a, data['distance'])
    return filtered_distance

    
def preprocess_data(df, window_size=20, apply_y_x_filter=False):
    """
    Process data within a time window around the maximum ground truth distance.
    """
    # Apply Butterworth filter
    df['distance'] = apply_butterworth_filter(df)
    
    # Find the point with the maximum ground truth distance
    max_gt_distance_point = df.loc[df['distance_gt'].idxmax(), 'timestamp']
    
    # Create a window around this point
    start_time = max_gt_distance_point - window_size / 2
    end_time = max_gt_distance_point + window_size / 2
    
    # Filter the dataframe
    df_filtered = df[(df['timestamp'] >= start_time) & (df['timestamp'] <= end_time)]
    
    if apply_y_x_filter:
        # Exclude points below y = x line with a buffer of 0.2
        mask = df_filtered['distance_gt'] >= (df_filtered['distance'] - 0.2)
        df_processed = df_filtered[mask]
    else:
        df_processed = df_filtered
    
    return df_processed

def ransac_regression(X, y, random_state):
    ransac = RANSACRegressor(random_state=random_state)
    ransac.fit(X.reshape(-1, 1), y)
    return ransac

def find_best_ransac(X, y, n_iterations=10):
    best_model = None
    best_error = float('inf')
    best_seed = None

    for seed in range(0, 100, 10):  # 10 seeds from 0 to 90
        model = ransac_regression(X, y, random_state=seed)
        y_pred = model.predict(X.reshape(-1, 1))
        error = mean_squared_error(y, y_pred)
        if error < best_error:
            best_error = error
            best_model = model
            best_seed = seed

    slope = best_model.estimator_.coef_[0]
    intercept = best_model.estimator_.intercept_
    return best_model, best_seed, slope, intercept, best_error

def process_uwb_data(directory, apply_y_x_filter=True):
    # Find and load the CSV file
    csv_path = os.path.join(directory, 'uwb.csv')
    if not os.path.exists(csv_path):
        print(f"Error: 'processed_uwb.csv' not found in {directory}")
        return

    # Read the CSV file
    df = pd.read_csv(csv_path)

    # Get unique endpoints
    endpoints = df['endpoints'].unique()

    # Create a directory for saving plots
    plots_dir = os.path.join(directory, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    # Prepare a list to store results for CSV
    results = []

    # Plot distance vs distance_gt for each endpoint
    for endpoint in endpoints:
        endpoint_data = df[df['endpoints'] == endpoint].sort_values('timestamp')
        
        # Preprocess data
        processed_data = preprocess_data(endpoint_data, apply_y_x_filter=apply_y_x_filter)
        
        if processed_data.empty:
            print(f"No data in the processed window for endpoint {endpoint}")
            continue

        X = processed_data['distance'].values
        y = processed_data['distance_gt'].values

        # Perform RANSAC regression and get the best model
        best_model, best_seed, slope, intercept, error = find_best_ransac(X, y)

        plt.figure(figsize=(10, 6))
        
        # Scatter plot of all data
        sns.scatterplot(data=endpoint_data, x='distance', y='distance_gt', alpha=0.3, label='All Data')
        
        # Scatter plot of processed data
        sns.scatterplot(data=processed_data, x='distance', y='distance_gt', alpha=0.7, color='red', label='Processed Data')
        
        # Plot y=x line
        max_val = max(endpoint_data['distance'].max(), endpoint_data['distance_gt'].max())
        plt.plot([0, max_val], [0, max_val], 'r--', label='y=x')

        # Plot best RANSAC line
        X_plot = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
        y_plot = best_model.predict(X_plot)
        plt.plot(X_plot, y_plot, 'g-', label=f'Best RANSAC (Seed: {best_seed}, Slope: {slope:.2f}, Intercept: {intercept:.2f}, MSE: {error:.4f})')

        plt.title(f'Distance vs Ground Truth Distance for Endpoint {endpoint}')
        plt.xlabel('Distance')
        plt.ylabel('Ground Truth Distance')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f'endpoint_{endpoint}_best_ransac.png'))
        plt.close()

        # Calculate average temperature and voltage
        avg_temp = processed_data['temperature'].mean()
        avg_voltage = processed_data['voltage'].mean()

        # Store results for CSV
        results.append({
            'endpoint': endpoint,
            'slope': slope,
            'intercept': intercept,
            'mse': error,
            'avg_temperature': avg_temp,
            'avg_voltage': avg_voltage
        })

        # Print information about the best model
        print(f"Endpoint {endpoint}:")
        print(f"  Total points: {len(endpoint_data)}")
        print(f"  Processed points: {len(processed_data)}")
        print(f"  Best Seed: {best_seed}, Slope: {slope:.2f}, Intercept: {intercept:.2f}, MSE: {error:.4f}")
        print(f"  Avg Temperature: {avg_temp:.2f}, Avg Voltage: {avg_voltage:.2f}")
        print()

    print(f"Plots saved in {plots_dir}")

    # Extract date from directory path
    date_str = extract_date_from_directory(directory)

    # Create calibrations directory if it doesn't exist
    calibrations_dir = '/home/pstreli/Documents/uwb_wearables/recording/processing/calibrations'
    os.makedirs(calibrations_dir, exist_ok=True)

    # Save results to CSV
    results_df = pd.DataFrame(results)
    csv_filename = f"{date_str}_calibration.csv"
    csv_path = os.path.join(calibrations_dir, csv_filename)
    results_df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process UWB data and create plots")
    parser.add_argument("directory", help="Directory containing the processed_uwb.csv file")
    parser.add_argument("--no-y-x-filter", action="store_true", help="Disable y=x filtering")
    args = parser.parse_args()

    process_uwb_data(args.directory, apply_y_x_filter=not args.no_y_x_filter)