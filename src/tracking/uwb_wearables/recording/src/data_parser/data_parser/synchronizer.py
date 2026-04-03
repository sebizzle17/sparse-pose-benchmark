import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from custom_interfaces.msg import ImuSync, CustomImu, UwbRange, UwbSync
from collections import defaultdict
import time

class CombinedSynchronizer(Node):
    def __init__(self):
        super().__init__('combined_synchronizer')
        
        # Declare parameters with default values
        self.declare_parameters(
            namespace='',
            parameters=[
                ('n_devices', 12),
                ('uwb_max_buffer_size', 5),
                ('uwb_publishing_timeout', 0.05),
                ('uwb_sync_interval', 0.01),
                ('imu_sync_interval', 0.01),
            ]
        )
        
        # Retrieve parameter values
        self.imu_sync_interval = self.get_parameter('imu_sync_interval').value
        self.n_devices = self.get_parameter('n_devices').value
        self.uwb_max_buffer_size = self.get_parameter('uwb_max_buffer_size').value
        self.uwb_publishing_timeout = self.get_parameter('uwb_publishing_timeout').value
        self.uwb_sync_interval = self.get_parameter('uwb_sync_interval').value

        # QoS profiles
        qos_profile_best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        qos_profile_reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # IMU-related setup
        self.imu_subscription = self.create_subscription(
            CustomImu,
            'imu',
            self.imu_callback,
            qos_profile_best_effort
        )
        self.imu_publisher = self.create_publisher(
            ImuSync,
            'imu_sync',
            qos_profile_best_effort
        )
        self.imu_message_buffers = defaultdict(list)
        self.imu_device_ids = set()
        self.imu_sync_sequence = 0
        
        # UWB-related setup
        self.uwb_subscription = self.create_subscription(
            UwbRange,
            'uwb',
            self.uwb_callback,
            qos_profile_reliable
        )
        self.uwb_publisher = self.create_publisher(
            UwbSync,
            'uwb_sync',
            qos_profile_reliable
        )
        self.uwb_buffer = defaultdict(lambda: defaultdict(list))
        self.uwb_sequence_timestamps = {}
        self.uwb_sequence_complete = defaultdict(set)

        # Timers for periodic processing
        self.imu_timer = self.create_timer(self.imu_sync_interval, self.process_and_publish_imu)
        self.uwb_timer = self.create_timer(self.uwb_sync_interval, self.check_and_publish_uwb)
                
        self.get_logger().info(f'Combined Synchronizer node has been started with {self.n_devices}')

    # IMU-related methods
    def imu_callback(self, msg):
        device_id = msg.header.frame_id
        self.imu_message_buffers[device_id].append(msg)
        self.imu_device_ids.add(device_id)
        # self.get_logger().debug(f'Received IMU message from device {device_id}. Total received: {self.imu_messages_received}')

    def process_and_publish_imu(self):
        if not self.imu_device_ids:
        #     self.get_logger().warn('No IMU devices registered yet')
            return

        for device_id in self.imu_device_ids:
            self.imu_message_buffers[device_id].sort(key=lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        
        messages_published = 0
        while self.has_imu_messages_from_all_devices():
            sync_msg = ImuSync()
            earliest_timestamp = float('inf')
            
            for device_id in self.imu_device_ids:
                msg = self.imu_message_buffers[device_id][0]
                timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                
                if timestamp < earliest_timestamp:
                    earliest_timestamp = timestamp
                
                sync_msg.imu.append(msg)
                self.imu_message_buffers[device_id].pop(0)
            
            if sync_msg.imu:
                sync_msg.header.stamp.sec = int(earliest_timestamp)
                sync_msg.header.stamp.nanosec = int((earliest_timestamp - int(earliest_timestamp)) * 1e9)
                sync_msg.header.frame_id = f'{self.imu_sync_sequence}'
                self.imu_sync_sequence += 1

                self.imu_publisher.publish(sync_msg)
                messages_published += 1
                # self.get_logger().debug(f'Published synchronized IMU data, sequence: {self.imu_sync_sequence - 1}')
        
        self.clean_old_imu_messages()

    def has_imu_messages_from_all_devices(self):
        result = all(len(buffer) > 0 for buffer in self.imu_message_buffers.values()) and len(self.imu_message_buffers) == len(self.imu_device_ids)
        # self.get_logger().debug(f'Has messages from all IMU devices: {result}')
        return result

    def clean_old_imu_messages(self):
        current_time = self.get_clock().now().seconds_nanoseconds()[0]
        for device_id in list(self.imu_device_ids):
            old_messages = 0
            while self.imu_message_buffers[device_id] and \
                  (current_time - (self.imu_message_buffers[device_id][0].header.stamp.sec + 
                                   self.imu_message_buffers[device_id][0].header.stamp.nanosec * 1e-9)) > self.imu_sync_interval:
                self.imu_message_buffers[device_id].pop(0)
                old_messages += 1
            # if old_messages:
            #     self.get_logger().debug(f'Removed {old_messages} old IMU messages from device {device_id}')

    # UWB-related methods
    def uwb_callback(self, msg: UwbRange):
        sequence = msg.sequence
        tag = msg.header.frame_id
        timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        
        self.uwb_buffer[sequence][tag].append(msg)
        
        if sequence not in self.uwb_sequence_timestamps or timestamp < self.uwb_sequence_timestamps[sequence]:
            self.uwb_sequence_timestamps[sequence] = timestamp
        
        if len(self.uwb_buffer[sequence][tag]) == 1:
            self.uwb_sequence_complete[sequence].add(tag)
        
        if len(self.uwb_buffer) > self.uwb_max_buffer_size:
            oldest_seq = min(self.uwb_buffer.keys())
            del self.uwb_buffer[oldest_seq]
            del self.uwb_sequence_timestamps[oldest_seq]
            del self.uwb_sequence_complete[oldest_seq]
        
    def check_and_publish_uwb(self):
        current_time = time.time()
        sequences_to_remove = []
        messages_published = 0
        
        for sequence, completed_tags in self.uwb_sequence_complete.items():
            if len(completed_tags) == self.n_devices or \
               current_time - self.uwb_sequence_timestamps[sequence] > self.uwb_publishing_timeout:
                self.publish_synchronized_uwb_data(sequence)
                sequences_to_remove.append(sequence)
                messages_published += 1
        
        for seq in sequences_to_remove:
            del self.uwb_buffer[seq]
            del self.uwb_sequence_timestamps[seq]
            del self.uwb_sequence_complete[seq]

    def publish_synchronized_uwb_data(self, sequence):
        synced_msg = UwbSync()
        seconds = int(self.uwb_sequence_timestamps[sequence])
        nanoseconds = int((self.uwb_sequence_timestamps[sequence] - seconds) * 1e9)
        
        synced_msg.header.stamp.sec = seconds
        synced_msg.header.stamp.nanosec = nanoseconds
        synced_msg.header.frame_id = f'{self.imu_sync_sequence}'
        
        for tag_messages in self.uwb_buffer[sequence].values():
            synced_msg.uwb.extend(tag_messages)
        
        self.uwb_publisher.publish(synced_msg)

def main(args=None):
    rclpy.init(args=args)
    combined_synchronizer = CombinedSynchronizer()
    
    try : 
        rclpy.spin(combined_synchronizer)
    except KeyboardInterrupt:
        pass
    finally:
        combined_synchronizer.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()