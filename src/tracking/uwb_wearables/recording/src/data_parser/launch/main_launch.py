import platform
import os
import sys
import yaml
from datetime import datetime

from ament_index_python.packages import get_package_share_directory

from launch_ros.actions import Node

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration

import serial.tools.list_ports

def get_prefix():
    if platform.system() == "Windows":
        return ["cmd.exe /K start"]
    else:
        return ["xterm -e"]
        
def format_portname(portname):
    if platform.system() == "Windows":
        return portname
    else:
        return '/dev/' + portname
    
def create_bag_path():
    base_dir = os.getcwd() 
    timestamp = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
    bag_name = f"rosbag2_{timestamp}"
    return os.path.join(base_dir, "rosbags", bag_name)

def generate_launch_description():

    # handy paths
    rosbag_path = create_bag_path()
    pacakge_path = os.path.realpath(get_package_share_directory('data_parser'))
    rviz_config_path =  pacakge_path + "/rviz_tfs_config.rviz"

    parameters_path = pacakge_path + "/parameters.yaml"

    optitrack_config = os.path.join(
       get_package_share_directory('mocap_optitrack_client'),
       'config',
       'natnetclient.yaml')

    # load parameters
    with open(parameters_path, 'r') as params_file:
        try:
            conf = yaml.safe_load(params_file)
        except yaml.YAMLError as e:
            print(e)
            return

    # get a list of available com ports
    ports = serial.tools.list_ports.comports()
    # print(ports)

    # list of processes to start
    processes = []

    # launch node for optitrack: gives me the ground truth position
    optitrack_node = Node(
          package='mocap_optitrack_client',
          executable='mocap_optitrack_client',
          name='natnet_client',
         parameters = [optitrack_config],
         arguments=['--ros-args', '--log-level', "warn"])

    processes.append(optitrack_node)

    # start the user input node
    user_input_node = Node(
       package= 'data_parser',
       executable='user_input',
       name='user_input',
       prefix=get_prefix(),
       output = 'screen',
       emulate_tty=True
    )
    processes.append(user_input_node)

    # start a new serial reader node for every available port: gives me IMU and
    # UWB data for every node
    if platform.system() == "Windows":
        print("\n WINDOWS ISSUE: Cannot launch process that uses a serial port here, use the .bat script instead\n")
        i = len(ports)
    else:
        i = 0
        for port in ports:
            print(port)
            serial_node = Node(
                package='data_parser',
                executable='serial_reader',
                name='serial_reader_'+ str(i),
                parameters=[
                    {
                        'port': format_portname(port.name),
                        'baud': 460800
                    }
                ])
            i = i+1
            processes.append(serial_node)
            print("added serial node")

    # start the online synchronization node 
    sync_node = Node(
        package= 'data_parser',
        executable='synchronizer',
        name='synchronizer',
        output = 'screen',
        parameters=[
            {
                'n_devices':i,
                'uwb_max_buffer_size': 5,
                'uwb_publishing_timeout': 0.05,
                'uwb_sync_interval': 0.01,
                'imu_sync_interval': 0.02,
            }
        ]
    )
    processes.append(sync_node)

    # start the monitoring node 
    monitor_node = Node(
       package= 'data_parser',
       executable='monitor',
       name='monitor',
       output = 'screen',
    )
    processes.append(monitor_node)

    # Finally, a rosbag node to record eveything
    rosbag_recording = ExecuteProcess(
            cmd = ['ros2', 'bag', 'record', '-a',"-o", rosbag_path],
            shell=True,
            output='screen'
            )
    processes.append(rosbag_recording)

    return LaunchDescription(processes)
