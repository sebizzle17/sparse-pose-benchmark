from misc.directory_scanner import scan_strict, scan_inclusive
from misc.rosbag_extractor import extract_rosbag
import os

root_directory = "../rosbags"
# root_directory = "../rosbags/send"
topics_to_extract = ['/mocap_rigid_bodies','/imu', '/uwb']
# topics_to_extract = ['/imu', '/uwb']


strict_results = scan_strict(root_directory)
inclusive_results = scan_inclusive(root_directory)

for rosbag in strict_results:
    print(f"Extracting: {rosbag}")
    extracted_data = extract_rosbag(rosbag, topics_to_extract)
    
    for topic, df in extracted_data.items():
        if topic in topics_to_extract:
            print(f"Topic: {topic}")
            print(df.head())
            print("\n")
            
            # Generate CSV filename
            csv_filename = f"{topic[1:]}.csv"  # Remove the leading '/'
            csv_path = os.path.join(rosbag, csv_filename)
            
            # Save dataframe to CSV
            df.write_csv(csv_path)
            print(f"Saved {topic} data to {csv_path}")
    
print("Extraction and CSV export completed.")