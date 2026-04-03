import json
import rclpy
from rclpy.node import Node

from std_msgs.msg import String
from custom_interfaces.msg import UwbRange ,DeviceStats, CustomImu
from mocap_optitrack_interfaces.msg import RigidBody, RigidBodyArray

import serial
import struct
import numpy as np
import platform
import math 

UWB_DATA_LEN = 12
IMU_DATA_LEN = 43
STATS_DATA_LEN = 17
# modified, more efficient readline function from  from https://github.com/pyserial/pyserial/issues/216#issuecomment-369414522
class ReadLine:
    def __init__(self, s):
        self.buf = bytearray()
        self.s = s
    
    def readline(self):
        i = self.buf.find(b"\n")
        if i >= 0:
            r = self.buf[:i+1]
            self.buf = self.buf[i+1:]
            return r
        while True:
            i = max(1, min(2048, self.s.in_waiting))
            data = self.s.read(i)
            ii = data.find(b"\n")
            if ii >= 0:
                r = self.buf + data[:ii+1]
                self.buf[0:] = data[ii+1:]
                return r
            elif len(data) > 0:
                self.buf.extend(data)
            else:
                return

class SerialReader(Node):

    def __init__(self):
        super().__init__('serial_reader')
        # check what os we're running on 

        self.is_windows = platform.system() == "Windows"

        # setup parameters
        self.declare_parameter(
            name ='port',
            value = '/dev/ttyUSB0',
            ignore_override = False )

        self.declare_parameter(
            name = 'baud',
            value = 921600,
            ignore_override = False)

        # start with an empty dict to hold the publishers we create
        self.all_publishers = {}

        self.imu_msg = CustomImu()
        self.uwb_msg = UwbRange()
        self.stats_msg = DeviceStats()

        # subscribe to user input topic
        self.user_input_subscription = self.create_subscription(
            String,
            'user_input',
            self.handle_user_input,
            10
        )
        
        # subscribe to ground truth topic 
        self.optitrack_subscription = self.create_subscription(
           RigidBodyArray,
           f'/mocap_rigid_bodies',
           self.handle_optitrack_rigid_body,
           10)
        
        # dict to keep track of latest ground truth 
        self.latest_gt ={}
        self.new_gt_available = False
        
        # lists to keep track of statistics
        self.uwb_temperature  = 0.0
        self.uwb_voltage = 0.0

        # declare parameters
        self.port = None
        self.baud = None

        # variable to store the latest user input
        self.user_input = None

        # configure serial port
        self.ser = None
        self.configure_serial()

        # Create ReadLine instance
        self.reader = ReadLine(self.ser)

        # flush input
        self.ser.flushInput()

        # timer
        timer_period =  0.0001
        self.timer = self.create_timer(timer_period, self.publish_data)

        # debug statistics about each sensor
        # Track how many IMU / UWB / STATS messages each sensor sent
        self.msg_counts = {
            "imu": 0,
            "uwb": 0,
            "stats": 0
        }

        # To compute message rates later
        self.msg_last_reset_time = self.get_clock().now()
        msg_recording_time = 10
        self.stats_timer = self.create_timer(msg_recording_time, self.print_message_stats)

        self.stats_summary_pub = self.create_publisher(String, 'sensor_statistics', 10)



    def print_message_stats(self):
        """Debug + publish how many IMU, UWB, STATS messages this device sent"""
        now = self.get_clock().now()
        elapsed = (now - self.msg_last_reset_time).nanoseconds / 1e9
        if elapsed <= 0:
            return

        # Compute message rates (Hz)
        imu_rate = self.msg_counts["imu"] / elapsed
        uwb_rate = self.msg_counts["uwb"] / elapsed
        stats_rate = self.msg_counts["stats"] / elapsed

        # Log nicely
        self.get_logger().info(
            f"\tIMU: {imu_rate:6.1f} Hz | UWB: {uwb_rate:6.1f} Hz | STATS: {stats_rate:6.1f} Hz"
        )

        # Prepare message for publisher
        msg = String()
        msg.data = json.dumps({
            "imu_msgs": self.msg_counts["imu"],
            "uwb_msgs": self.msg_counts["uwb"],
            "stats_msgs": self.msg_counts["stats"],
            "imu_rate_hz": imu_rate,
            "uwb_rate_hz": uwb_rate,
            "stats_rate_hz": stats_rate,
            "interval_sec": elapsed
        })
        self.stats_summary_pub.publish(msg)

        # Reset counters and timer
        self.msg_counts = {"imu": 0, "uwb": 0, "stats": 0}
        self.msg_last_reset_time = now



    def handle_user_input(self, msg):
        key = msg.data
        self.get_logger().warning(f'got user message {key}')
        if key == 's':
            self.get_logger().warning(f'Starting data stream on {self.port}')
            self.user_input = key
            cmd = bytearray(key,'ascii')
            cr_lf = bytes('\r\n', 'ascii')
            self.ser.write(cmd + cr_lf)

        elif key == 'q':
            self.get_logger().info(f'Pause streaming on {self.port}')
            cmd = bytearray(key,'ascii')
            cr_lf = bytes('\r\n', 'ascii')
            self.ser.write(cmd + cr_lf)
        
        elif key == 'd':
            self.get_logger().info(f'Disable UWB on {self.port}')
            cmd = bytearray(key,'ascii')
            cr_lf = bytes('\r\n', 'ascii')
            self.ser.write(cmd + cr_lf)

        elif key == 'e':
            self.get_logger().info(f'Enable UWB on {self.port}')
            cmd = bytearray(key,'ascii')
            cr_lf = bytes('\r\n', 'ascii')
            self.ser.write(cmd + cr_lf)
        else:
            self.get_logger().info(f'Unknown command: {key}')
    
    def handle_optitrack_rigid_body(self, msg):
       # message is rigid body array
       n_RB = len(msg.rigid_bodies)
       self.new_gt_available = True
        
       for i in range(0, n_RB):
           if (msg.rigid_bodies[i].valid):
               self.latest_gt.update({
                   (msg.rigid_bodies[i].id-1): # server starts by assignign id 1 to the first rigid body
                   {
                       "x": msg.rigid_bodies[i].pose_stamped.pose.position.x,
                       "y": msg.rigid_bodies[i].pose_stamped.pose.position.y,
                       "z": msg.rigid_bodies[i].pose_stamped.pose.position.z,
                       "qx":msg.rigid_bodies[i].pose_stamped.pose.orientation.x,
                       "qy":msg.rigid_bodies[i].pose_stamped.pose.orientation.y,
                       "qz":msg.rigid_bodies[i].pose_stamped.pose.orientation.z,
                       "qw":msg.rigid_bodies[i].pose_stamped.pose.orientation.w
                   }
               })

    def configure_serial(self):

        # get the number of boards from parameters
        self.port =  self.get_parameter('port').get_parameter_value().string_value
        self.baud = self.get_parameter('baud').get_parameter_value().integer_value

        try:
            if self.is_windows:
                self.ser = serial.Serial(self.port, self.baud)
                self.ser.timeout = 0.1
            else:
                bytesize = 8
                parity = "N"
                stopbits = 1

                self.ser = serial.Serial(self.port, self.baud, bytesize, parity, stopbits)
                self.ser.timeout = 0.1
            self.get_logger().info(f"Successfully openend serial port: {self.port} at rate {self.baud}")
        
        except serial.SerialException as e:
             self.get_logger().error(f'Failed to open port {self.port}: {str(e)}') 
             self.ser = None

    def unescape(self, line):

        # On the FW side: a message is framed by a "\n" character which happens
        # to be 0x0A. So to make sure we don't lose all messages that have an
        # 0x0A character we replace all the 0x0A characters by adding 0x7D before
        # and flipping bit 5 of 0x0A. Similarly, to make sure we don't lose
        # legitimate 0x7D bytes, we also add 0x7D before and flip bit 5 of 0x7D...

        # We need to undo this encoding here
        line = line.replace(b'\x7D\x2A', b'\x0A')
        line = line.replace(b'\x7D\x5D', b'\x7D')

        return line

    def timestamp_to_msg(self, time_ms):

        sec = int(time_ms // 1000) # floor division
        nanosec = int((time_ms - sec * 1000) * 1000)

        assert (sec >= 0 and nanosec >= 0), f"timestamp split went wrong : {time_ms} returned {sec} and {nanosec}"

        return sec, nanosec
    
    def calculate_distance(self, point1, point2):
        return math.sqrt(
            (point1['x'] - point2['x'])**2 +
            (point1['y'] - point2['y'])**2 +
            (point1['z'] - point2['z'])**2
        )

    def publish_data(self):

        line  = self.reader.readline()
        if line:
            # drop end of line character(s)
            line = line[:-1]

            # correct any escaped characters
            line = self.unescape(line)
            # check length
            if len(line) == IMU_DATA_LEN:

                # check if the publisher we want to post to already exists, create a new one if it doesn't
                if not (self.all_publishers.get('imu', False)):
                    self.all_publishers['imu'] = self.create_publisher(CustomImu, f'imu', 10)
                    self.get_logger().info(f'Register new imu publisher: /imu')

                publisher = self.all_publishers['imu']

                # unpack the data
                values = [list(struct.unpack('I', line[0:4])),        # timestamp
                        list(struct.unpack('B', line[4:5])),          # board id
                        list(struct.unpack('f', line[5:9])),          # ax
                        list(struct.unpack('f', line[9:13])),         # ay
                        list(struct.unpack('f', line[13:17])),        # az
                        list(struct.unpack('f', line[17:21])),        # gx
                        list(struct.unpack('f', line[21:25])),        # gy
                        list(struct.unpack('f', line[25:29])),        # gz
                        list(struct.unpack('f', line[29:33])),        # mx
                        list(struct.unpack('f', line[33:37])),        # my
                        list(struct.unpack('f', line[37:41])),        # mz
                        list(struct.unpack('H', line[41:]))]          # seq

                parsed_line = np.concatenate(values)

                device = str(parsed_line[1])
                device_int = parsed_line[1]
                self.msg_counts["imu"]+= 1
                # publish IMU message
                self.imu_msg.header.stamp = self.get_clock().now().to_msg()

                # use incoming timestamp from the device
                # self.imu_msg.header.stamp.sec , self.imu_msg.header.stamp.nanosec  = self.timestamp_to_msg(parsed_line[0])
                self.imu_msg.header.frame_id = device # same as the UWB address
                # self.imu_msg.header.seq = parsed_line[-1] # ROS2 header doesn't have a sequence number

                # converting raw int16 to engineerings units:
                # Accelerometer full scale: data arrives already converted to g
                self.imu_msg.linear_acceleration.x = parsed_line[2]
                self.imu_msg.linear_acceleration.y = parsed_line[3]
                self.imu_msg.linear_acceleration.z = parsed_line[4]

                # Gyroscope arrives already converted in rad/s
                self.imu_msg.angular_velocity.x = parsed_line[5]
                self.imu_msg.angular_velocity.y = parsed_line[6]
                self.imu_msg.angular_velocity.z = parsed_line[7]

                # Magnetometer data arrives in , use orientation message to hold it
                self.imu_msg.magnetic_field.x =  parsed_line[8]
                self.imu_msg.magnetic_field.y =  parsed_line[9]
                self.imu_msg.magnetic_field.z =  parsed_line[10]
                
                # if available, add ground truth 
                lastest_pose = self.latest_gt.get(device_int, None)
                # self.get_logger().info(f'gt:{self.latest_gt.get(device_int, None)}')

                if lastest_pose is not None:
                    self.imu_msg.position.x = lastest_pose.get("x", None)
                    self.imu_msg.position.y = lastest_pose.get("y", None)
                    self.imu_msg.position.z = lastest_pose.get("z", None)
                    self.imu_msg.orientation.x = lastest_pose.get("qx", None)
                    self.imu_msg.orientation.y = lastest_pose.get("qy", None)
                    self.imu_msg.orientation.z = lastest_pose.get("q" \
                    "" \
                    "z", None)
                    self.imu_msg.orientation.w = lastest_pose.get("qw", None)
                else:
                    self.imu_msg.position.x = float('nan')
                    self.imu_msg.position.y = float('nan')
                    self.imu_msg.position.z = float('nan')
                    self.imu_msg.orientation.x = float('nan')
                    self.imu_msg.orientation.y = float('nan')
                    self.imu_msg.orientation.z = float('nan')
                    self.imu_msg.orientation.w = float('nan')
                    
                
                publisher.publish(self.imu_msg)

            elif len(line) == UWB_DATA_LEN : #UWB

                # check if the publisher we want to post to already exists, create a new one if it doesn't
                if not (self.all_publishers.get('uwb', False)):
                    self.all_publishers['uwb'] = self.create_publisher(UwbRange, f'uwb', 10)
                    self.get_logger().info(f'Register new uwb publisher: /uwb')

                publisher = self.all_publishers['uwb']

                # unpack the data
                values = [list(struct.unpack('I', line[0:4])),        # timestamp
                        list(struct.unpack('B', line[4:5])),          # sender board id
                        list(struct.unpack('B', line[5:6])),          # remote device id
                        list(struct.unpack('f', line[6:10])),         # distance
                        list(struct.unpack('H', line[10:]))]          # seq

                parsed_line = np.concatenate(values)
                
                # self.uwb_msg.header.stamp.seq = parsed_line[-1] # ROS2 header doesn't have a sequence number

                # self.uwb_msg.header.stamp.sec, self.uwb_msg.header.stamp.nanosec = self.timestamp_to_msg(parsed_line[0])
                self.uwb_msg.header.stamp = self.get_clock().now().to_msg()
                self.uwb_msg.header.frame_id = str(parsed_line[1])

                ep1 = int(parsed_line[1])
                ep2 = int(parsed_line[2])

                self.msg_counts["uwb"] += 1
                
                self.uwb_msg.endpoints = str(ep1) + str(ep2)
                self.uwb_msg.distance = parsed_line[3]
                self.uwb_msg.temperature = float(self.uwb_temperature)
                self.uwb_msg.voltage = float(self.uwb_voltage)
                self.uwb_msg.sequence = int(parsed_line[-1])
                
                # if ground truth is available, calculate distance between endpoints and add it
                ep1_gt = self.latest_gt.get(ep1, None)
                ep2_gt = self.latest_gt.get(ep2, None)
                
                if (ep1_gt is not None) and (ep2_gt is not None):
                    self.uwb_msg.distance_gt = self.calculate_distance(ep1_gt, ep2_gt)
                else:
                    self.uwb_msg.distance_gt = float('nan')
                publisher.publish(self.uwb_msg)
                
            elif len(line) == STATS_DATA_LEN:
                # check if the publisher we want to post to already exists, create a new one if it doesn't
                if not (self.all_publishers.get('stats', False)):
                    self.all_publishers['stats'] = self.create_publisher(DeviceStats, f'stats', 10)
                    self.get_logger().info(f'Register new imu publisher: /stats')

                publisher = self.all_publishers['stats']

                values = [list(struct.unpack('I', line[0:4])),        # timestamp
                        list(struct.unpack('B', line[4:5])),          # sender board id
                        list(struct.unpack('B', line[5:6])),          # battery percentage
                        list(struct.unpack('f', line[6:10])),         # uwb module temperature
                        list(struct.unpack('f', line[10:14])),        # uwb module voltage
                        list(struct.unpack('b', line[14:15])),        # ble connection rssi
                        list(struct.unpack('H', line[15:]))]          # seq

                parsed_line = np.concatenate(values)
                # self.get_logger().info(f'parsed stats time {parsed_line[0]}, id {parsed_line[1]}, batt {parsed_line[2]}, temp {parsed_line[3]}, volt {parsed_line[4]}, rssi {parsed_line[5]}, seq {parsed_line[6]}')

                device_int = int(parsed_line[1])
                self.msg_counts["stats"] += 1
                
                self.stats_msg.header.stamp = self.get_clock().now().to_msg()
                self.stats_msg.header.frame_id = str(parsed_line[1])
                self.stats_msg.device = int(parsed_line[1])
                self.stats_msg.battery_level =  int(parsed_line[2])
                self.uwb_temperature = float(parsed_line[3])
                self.uwb_voltage = float(parsed_line[4])
                self.stats_msg.ble_rssi = int(parsed_line[5])
                
                publisher.publish(self.stats_msg)

            else:
                self.get_logger().info(f'Unrecognised message, length {len(line)}')
             
               
def main(args=None):
    rclpy.init(args=args)

    serial_reader = SerialReader()
    serial_reader._allow_undeclared_parameters = True

    try:
        rclpy.spin(serial_reader)

    except KeyboardInterrupt:
        serial_reader.ser.close
        pass

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    serial_reader.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
