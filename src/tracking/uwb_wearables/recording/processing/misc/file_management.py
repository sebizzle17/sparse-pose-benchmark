import re
import os

def extract_date_from_directory(directory):
    """
    Extract date from directory path in the format xxxxx_YYYY_MM_DD_xxx
    
    :param directory: Path to the directory
    :return: Extracted date string in format YYYY_MM_DD, or None if not found
    """
    match = re.search(r'(\d{4}_\d{2}_\d{2})', directory)
    if match:
        return match.group(1)
    return None

def get_calibration_file(directory, calibration_dir='/home/ws/processing/calibrations'):
    """
    Get the calibration file path based on the date extracted from the directory
    
    :param directory: Path to the input directory
    :param calibration_dir: Path to the calibration files directory
    :return: Path to the calibration file, or None if not found
    """
    date = extract_date_from_directory(directory)
    if date:
        calibration_file = os.path.join(calibration_dir, f"{date}_calibration.csv")
        if os.path.exists(calibration_file):
            return calibration_file
    return None

def reorder_pl_dataframe_column(df, new_position, col_name):
    neworder=df.columns
    neworder.remove(col_name)
    neworder.insert(new_position,col_name)
    return df.select(neworder)