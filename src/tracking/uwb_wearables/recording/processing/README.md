# Processing rosbags

1) Extract sensor data from all rosbags that haven't been processed yet. This creates `imu.csv` and `uwb.csv` files for each rosbag
```bash
python3 main.py
```
2) Call `get_bag_statistics.py` with the path to a rosbag to get stats. Use option `-p` to plot. Use option `-f` to analyse the processing output.

3) If the bag is a calibration recording, call `generate_calibration.py` with the path to the rosbag directory. It will create a csv file in the `calibrations` directory. You might have to change the input path from `uwb_processed.csv` to `uwb.csv`, as well as the output calibration path `calibrations_dir`.

3) Call `process_rosbag.py` to process extracted data. This will:
    * clean up IMU data
    * calculate estimated orientation and world-frame acceleration
    * clean up UWB data
    * calibrate UWB data using last saved calibration parameters
    * sync IMU and UWB data

The outputs are 3 csv files: `processed_imu.csv`, `processed_uwb.csv` and `imu_uwb_sequence_matching.csv`

4) TODO: add in UWB EKF filtering to this process. Right now it's done separately using the 3 csv output files.
