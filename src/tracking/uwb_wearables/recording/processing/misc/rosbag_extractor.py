import polars as pl
from pathlib import Path
from rosbags.rosbag2 import Reader
from rosbags.serde import deserialize_cdr
from rosbags.typesys import get_types_from_msg, register_types
from tqdm import tqdm

def scan_and_register_messages(directory, package_name):
    """
    Scan a directory for .msg files and register them.
    
    Args:
    directory (str): Path to the directory containing .msg files
    package_name (str): Name of the ROS package (e.g., 'custom_interfaces')
    """
    dir_path = Path(directory)
    for msg_file in dir_path.glob('*.msg'):
        msg_name = msg_file.stem
        msg_type = f"{package_name}/msg/{msg_name}"
        msgdef = msg_file.read_text(encoding='utf-8')
        register_types(get_types_from_msg(msgdef, msg_type))
        # print(f"Registered message type: {msg_type}")
        
def register_custom_messages():
    """Scan directories and register all custom message types."""
    custom_msg_dirs = {
        "/home/pstreli/Documents/uwb_wearables/recording/src/custom_interfaces/msg": "custom_interfaces",
        "/home/pstreli/Documents/uwb_wearables/recording/src/ros2-mocap_optitrack/mocap_optitrack_interfaces/msg": "mocap_optitrack_interfaces"
    }
    
    for directory, package_name in custom_msg_dirs.items():
        scan_and_register_messages(directory, package_name)

def msg_to_dict(msg):
    """
    Convert a ROS message to a dictionary.
    
    Args:
    msg: ROS message object
    
    Returns:
    dict: Dictionary representation of the message
    """
    if hasattr(msg, '__dict__'):
        return {k: msg_to_dict(v) for k, v in msg.__dict__.items() if not k.startswith('_')}
    elif hasattr(msg, '__slots__'):
        return {field: msg_to_dict(getattr(msg, field)) for field in msg.__slots__}
    elif isinstance(msg, (int, float, str, bool)):
        return msg
    elif isinstance(msg, list):
        return [msg_to_dict(item) for item in msg]
    elif isinstance(msg, dict):
        return {k: msg_to_dict(v) for k, v in msg.items()}
    else:
        return str(msg)  # fallback for unknown types


def extract_imu(msg, timestamp):
    """
    Extract specific fields from CustomImu message.
    
    Args:
    msg: CustomImu message
    timestamp: Timestamp of the message
    
    Returns:
    list: List of dictionaries containing extracted data for each IMU
    """
    extracted_data = []
    imu_data = {
        'timestamp': timestamp,
        'device': msg.header.frame_id,
        'ax': msg.linear_acceleration.x,
        'ay': msg.linear_acceleration.y,
        'az': msg.linear_acceleration.z,
        'gx': msg.angular_velocity.x,
        'gy': msg.angular_velocity.y,
        'gz': msg.angular_velocity.z,
        'mx': msg.magnetic_field.x,
        'my': msg.magnetic_field.y,
        'mz': msg.magnetic_field.z,
        'x_gt': msg.position.x,
        'y_gt': msg.position.y,
        'z_gt': msg.position.z,
        'qx_gt': msg.orientation.x,
        'qy_gt': msg.orientation.y,
        'qz_gt': msg.orientation.z,
        'qw_gt': msg.orientation.w
    }
    extracted_data.append(imu_data)
    
    return extracted_data

def extract_imusync(msg, timestamp):
    """
    Extract specific fields from ImuSync message.
    
    Args:
    msg: ImuSync message
    timestamp: Timestamp of the message
    
    Returns:
    list: List of dictionaries containing extracted data for each IMU
    """
    extracted_data = []
    for imu in msg.imu:
        imu_data = {
            'timestamp': timestamp,
            'device': imu.header.frame_id,
            'ax': imu.linear_acceleration.x,
            'ay': imu.linear_acceleration.y,
            'az': imu.linear_acceleration.z,
            'gx': imu.angular_velocity.x,
            'gy': imu.angular_velocity.y,
            'gz': imu.angular_velocity.z,
            'mx':imu.magnetic_field.x,
            'my':imu.magnetic_field.y,
            'mz':imu.magnetic_field.z,
            'x_gt': imu.position.x,
            'y_gt': imu.position.y,
            'z_gt': imu.position.z,
            'qx_gt': imu.orientation.x,
            'qy_gt': imu.orientation.y,
            'qz_gt': imu.orientation.z,
            'qw_gt': imu.orientation.w
        }
        extracted_data.append(imu_data)
    return extracted_data

def extract_optitrack(msg, timestamp):
    """
    Extract specific fields from mocap_rigid_bodies message.
    
    Args:
    msg: mocap_rigid_bodies message
    timestamp: Timestamp of the message
    
    Returns:
    list: List of dictionaries containing extracted data for each rigid body
    """
    extracted_data = []
    for rigid_body in msg.rigid_bodies:
        rigid_body_data = {
            'timestamp': timestamp,
            'device': rigid_body.id -1,
            'x': rigid_body.pose_stamped.pose.position.x,
            'y': rigid_body.pose_stamped.pose.position.y,
            'z': rigid_body.pose_stamped.pose.position.z,
            'qx': rigid_body.pose_stamped.pose.orientation.x,
            'qy': rigid_body.pose_stamped.pose.orientation.y,
            'qz': rigid_body.pose_stamped.pose.orientation.z,
            'qw': rigid_body.pose_stamped.pose.orientation.w
        }
        extracted_data.append(rigid_body_data)
    return extracted_data

def extract_uwb(msg, timestamp):
    """
    Extract specific fields from UwbRange message.
    
    Args:
    msg: UwbRange message
    timestamp: Timestamp of the message
    
    Returns:
    list: List of dictionaries containing extracted data for each UWB range
    """
    extracted_data = []
    
    uwb_data = {
        'timestamp': timestamp,
        'endpoints': msg.endpoints,
        'distance': msg.distance,
        'distance_gt': msg.distance_gt,
        'temperature': msg.temperature,
        'voltage': msg.voltage,
        'sequence': msg.sequence
    }
    extracted_data.append(uwb_data)
    return extracted_data        


def extract_uwbsync(msg, timestamp):
    """
    Extract specific fields from UwbSync message.
    
    Args:
    msg: UwbSync message
    timestamp: Timestamp of the message
    
    Returns:
    list: List of dictionaries containing extracted data for each UWB range
    """
    extracted_data = []
    for uwb in msg.uwb:
        uwb_data = {
            'timestamp': timestamp,
            'endpoints': uwb.endpoints,
            'distance': uwb.distance,
            'distance_gt': uwb.distance_gt,
            'temperature': uwb.temperature,
            'voltage': uwb.voltage,
            'sequence': uwb.sequence
        }
        extracted_data.append(uwb_data)
    return extracted_data        


def extract_rosbag(bagfile_path, topics_to_extract=None):
    """
    Extract data from a ROS bag file into Polars dataframes.
    
    Args:
    bagfile_path (str): Path to the ROS bag file.
    topics_to_extract (list): List of topics to extract. If None, all topics are extracted.
    
    Returns:
    dict: A dictionary where keys are topic names and values are Polars dataframes.
    """
    register_custom_messages()
    
    dataframes = {}
    
    # Estimate total messages based on file size
    total_size = sum(f.stat().st_size for f in Path(bagfile_path).glob('*') if f.is_file())
    estimated_messages = total_size // 1000  # Rough estimate, adjust if needed
    
    with Reader(bagfile_path) as reader:
        # Initialize dataframes for specified topics or all topics if none specified
        for connection in reader.connections:
            if topics_to_extract is None or connection.topic in topics_to_extract:
                dataframes[connection.topic] = []
        
        # Process messages with progress bar
        with tqdm(total=estimated_messages, desc="Extracting messages", unit="msg") as pbar:
            for connection, timestamp, rawdata in reader.messages():
                topic = connection.topic
                
                # Skip topics not in the list if a list is provided
                if topics_to_extract is not None and topic not in topics_to_extract:
                    pbar.update(1)
                    continue
                
                
                msg = deserialize_cdr(rawdata, connection.msgtype)
                
                if topic == '/imu_sync':
                    extracted_data = extract_imusync(msg, timestamp * 1e-9)
                    dataframes[topic].extend(extracted_data)
                elif topic == '/imu':
                    extracted_data = extract_imu(msg, timestamp * 1e-9)
                    dataframes[topic].extend(extracted_data)
                elif topic == '/uwb':
                    extracted_data = extract_uwb(msg, timestamp * 1e-9)
                    dataframes[topic].extend(extracted_data)                  
                elif topic == '/uwb_sync':
                    extracted_data = extract_uwbsync(msg, timestamp * 1e-9)
                    dataframes[topic].extend(extracted_data)
                elif topic == '/mocap_rigid_bodies':
                    extracted_data = extract_optitrack(msg, timestamp * 1e-9)
                    dataframes[topic].extend(extracted_data)
                else:
                    # Convert message to dictionary
                    msg_dict = msg_to_dict(msg)
                    if isinstance(msg_dict, dict):
                        msg_dict['timestamp'] = timestamp * 1e-9  # Convert to seconds
                    else:
                        msg_dict = {'data': msg_dict, 'timestamp': timestamp * 1e-9}
                
                    dataframes[topic].append(msg_dict)
                
                pbar.update(1)
                
                # If we've exceeded our estimate, increase the total
                if pbar.n >= pbar.total:
                    pbar.total += estimated_messages // 2
    
    # Convert lists of dictionaries to Polars dataframes
    for topic, data in dataframes.items():
        if data:  # Check if the list is not empty
            dataframes[topic] = pl.DataFrame(data)
        else:
            dataframes[topic] = pl.DataFrame()  # Empty dataframe if no messages
    
    return dataframes

# def extract_rosbag(bagfile_path):
#     """
#     Extract data from a ROS bag file into Polars dataframes.
    
#     Args:
#     bagfile_path (str): Path to the ROS bag file.
    
#     Returns:
#     dict: A dictionary where keys are topic names and values are Polars dataframes.
#     """
#     register_custom_messages()
    
#     dataframes = {}
    
#     with Reader(bagfile_path) as reader:
#         for connection in reader.connections:
#             dataframes[connection.topic] = []
        
#         for connection, timestamp, rawdata in reader.messages():
#             topic = connection.topic
#             msg = deserialize_cdr(rawdata, connection.msgtype)
            
#             if topic == '/imu_sync':
#                 extracted_data = extract_imusync(msg, timestamp * 1e-9)
#                 dataframes[topic].extend(extracted_data)
#             elif topic == '/uwb_sync':
#                 extracted_data = extract_uwbsync(msg, timestamp * 1e-9)
#                 dataframes[topic].extend(extracted_data)
#             else:
#                 # Convert message to dictionary
#                 msg_dict = msg_to_dict(msg)
#                 if isinstance(msg_dict, dict):
#                     msg_dict['timestamp'] = timestamp * 1e-9  # Convert to seconds
#                 else:
#                     msg_dict = {'data': msg_dict, 'timestamp': timestamp * 1e-9}
                
#                 dataframes[topic].append(msg_dict)
    
#     # Convert lists of dictionaries to Polars dataframes
#     for topic, data in dataframes.items():
#         if data:  # Check if the list is not empty
#             dataframes[topic] = pl.DataFrame(data)
#         else:
#             dataframes[topic] = pl.DataFrame()  # Empty dataframe if no messages
    
#     return dataframes

# if __name__ == "__main__":
#     bagfile_path = "/path/to/your/rosbag/file"
#     extracted_data = extract_rosbag(bagfile_path)
    
#     for topic, df in extracted_data.items():
#         print(f"Topic: {topic}")
#         print(df.head())
#         print("\n")
