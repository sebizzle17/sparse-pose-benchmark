import threading
import rclpy
import os

from std_msgs.msg import String

NODE_NAME = "user_input"


def handle_keyboard(publisher):
    guide = (
        "Supported Commands\n"
        + "'s': start streaming\n"
        + "'q': stop streaming\n"
        + "'d': disable UWB\n"
        + "'e': enable UWB\n"
    )
    print(guide)

    while True:
        menu = input("Input the menu: ")
        msg = String()
        msg.data = menu
        publisher.publish(msg)
        print(" \n>>> command is published : {0}".format(msg))


def main(args=None):
    rclpy.init(args=args)

    node = rclpy.create_node(NODE_NAME)
    publisher = node.create_publisher(String, NODE_NAME, 1)

    th = threading.Thread(target=handle_keyboard, args=(publisher,))
    th.start()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
