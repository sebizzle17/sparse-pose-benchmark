import os
from typing import List

def scan_strict(root_dir: str) -> List[str]:
    """
    Scans the given directory and its subdirectories, adding paths to a list
    if they contain exactly two files: 'metadata.yaml' and a file starting with 'rosbag2_'.

    Args:
    root_dir (str): The root directory to start the search from.

    Returns:
    List[str]: A list of directory paths meeting the criteria.
    """
    result = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if len(filenames) == 2:
            if 'metadata.yaml' in filenames and any(f.startswith('rosbag2_') for f in filenames):
                result.append(dirpath)
    return result

def scan_inclusive(root_dir: str) -> List[str]:
    """
    Scans the given directory and its subdirectories, adding paths to a list
    if they contain 'metadata.yaml' and a file starting with 'rosbag2_',
    regardless of other files present.

    Args:
    root_dir (str): The root directory to start the search from.

    Returns:
    List[str]: A list of directory paths meeting the criteria.
    """
    result = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if 'metadata.yaml' in filenames and any(f.startswith('rosbag2_') for f in filenames):
            result.append(dirpath)
    return result