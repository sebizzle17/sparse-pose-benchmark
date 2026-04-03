import rclpy
from rclpy.node import Node
from std_msgs.msg import Header
from custom_interfaces.msg import DeviceStats, CustomImu, UwbRange
#from mocap_optitrack_interfaces.msg import RigidBodyArray
import tkinter as tk
from tkinter import ttk
import time

class DashboardNode(Node):
    def __init__(self):
        super().__init__('dashboard_node')
        
        # Create a dictionary to store device information
        self.devices = {}

        # Initialize the GUI
        self.root = tk.Tk()
        self.root.title("Device Dashboard")
        
        # Create a treeview to display the device information
        self.tree = ttk.Treeview(self.root, columns=("Device", "RSSI", "Battery Level", "IMU", "UWB"), show='headings')
        self.tree.heading("Device", text="Device")
        self.tree.heading("RSSI", text="RSSI")
        self.tree.heading("Battery Level", text="Battery Level")
        self.tree.heading("IMU", text="IMU")
        self.tree.heading("UWB", text="UWB")
        #self.tree.heading("Mocap", text="Mocap")
        self.tree.pack(fill=tk.BOTH, expand=True)
        
        # Subscribe to the topics
        self.create_subscription(DeviceStats, 'stats', self.stats_callback, 10)
        self.create_subscription(CustomImu, 'imu', self.imu_callback, 10)
        self.create_subscription(UwbRange, 'uwb', self.uwb_callback, 10)
        #self.create_subscription(RigidBodyArray, 'mocap_rigid_bodies', self.mocap_callback, 10)
        
        self.sensors_update_delay = 5 # in seconds

        # Start the GUI update loop
        self.root.after(100, self.ros_spin)
        self.root.mainloop()

    def stats_callback(self, msg):
        device_id = msg.header.frame_id
        if device_id not in self.devices:
            self.devices[device_id] = {
                "rssi": 0,
                "battery_level": 0,
                "imu_last_seen": 0,
                "uwb_last_seen": 0
            }
        self.devices[device_id].update({
            "rssi": msg.ble_rssi,
            "battery_level": msg.battery_level
        })
        self.root.after(0, self.update_gui)

    def imu_callback(self, msg):
        device_id = msg.header.frame_id  # Assuming CustomImu has a header with frame_id
        if device_id in self.devices:
            self.devices[device_id]["imu_last_seen"] = time.time()
        self.root.after(0, self.update_gui)

    def uwb_callback(self, msg):
        device_id = msg.header.frame_id  # Assuming UwbRange has a header with frame_id
        if device_id in self.devices:
            self.devices[device_id]["uwb_last_seen"] = time.time()
        self.root.after(0, self.update_gui)
        
    #def mocap_callback(self, msg):
    #    for rigid_body in msg.rigid_bodies:
    #        if rigid_body.valid:
    #            device_id = str(float(rigid_body.id - 1))             
    #            if device_id in self.devices:
    #                self.devices[device_id]["mocap_last_seen"] = time.time()
    #    self.root.after(0, self.update_gui)


    def update_gui(self):
        current_time = time.time()
        for device_id, data in self.devices.items():
            rssi = data["rssi"]
            battery_level = data["battery_level"]
            imu_status = (current_time - data["imu_last_seen"]) <= self.sensors_update_delay
            uwb_status = (current_time - data["uwb_last_seen"]) <= self.sensors_update_delay
            #mocap_status = (current_time - data["mocap_last_seen"]) <= self.sensors_update_delay

            rssi_color = "red" if rssi < -60 else "black"
            battery_color = "red" if battery_level < 25 else "black"
            imu_circle = "OK" if imu_status else "-"
            uwb_circle = "OK" if uwb_status else "-"
            #mocap_circle = "OK" if mocap_status else "-"

            # Update or insert device information in the treeview
            if self.tree.exists(device_id):
                self.tree.item(device_id, values=(device_id, rssi, battery_level, imu_circle, uwb_circle), tags=(device_id,))
            else:
                self.tree.insert("", "end", iid=device_id, values=(device_id, rssi, battery_level, imu_circle, uwb_circle), tags=(device_id,))
                
            self.tree.tag_configure(device_id, foreground=rssi_color if rssi < -60 else battery_color)

        # Force update the GUI
        self.root.update_idletasks()

    def ros_spin(self):
        rclpy.spin_once(self, timeout_sec=0.1)
        self.root.after(100, self.ros_spin)

def main(args=None):
    rclpy.init(args=args)
    dashboard_node = DashboardNode()
    try:
        dashboard_node.root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        dashboard_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
