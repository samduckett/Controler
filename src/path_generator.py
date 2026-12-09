#!/usr/bin/env python3


import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
import time

from control.action import PathAction
from rclpy.action import ActionClient


class PathGenerator(Node):
    def __init__(self, px, py, pth, frame):
        super().__init__("path_generator")

        self.px = px
        self.py = py
        self.pth = pth
        self.frame = frame

        # note the topic that the path is being published to
        # self.send_path = self.create_publisher(Path, "/nav_path", 10)
        self.get_logger().info("test path node started")

        self._client = ActionClient(self, PathAction, "pathaction")

        self.done = False
        # time.sleep(0.25)

        # self.generate_path()

    def convert_to_nav_msg(self, path: list[tuple]):
        new_path = []
        # path_message = Path()

        for position in path:
            pose_message = PoseStamped()
            pose_message.header.stamp = self.get_clock().now().to_msg()
            pose_message.header.frame_id = self.frame
            pose_message.pose.position.x = float(position[0])
            pose_message.pose.position.y = float(position[1])
            new_path.append(pose_message)

        # path_message.header.stamp = self.get_clock().now().to_msg()
        # path_message.header.frame_id = self.frame
        # path_message.poses = new_path

        return new_path

    def generate_path(self):
        path_array = [
            (0.0, 0),
            (0.03, 0.0),
            (0.06, 0.0),
            (0.09, 0.03),
            (0.12, 0.06),
            (0.15, 0.06),
            (0.18, 0.06),
            (0.21, 0.06),
            (0.24, 0.06),
            (0.24, 0.06),
            (0.27, 0.03),
            (0.30, 0.0),
            (0.33, 0.0),
            (0.36, 0.0),
            (0.36, -0.03),
            (0.36, -0.06),
            (0.36, -0.09),
            (0.36, -0.12),
            (0.36, -0.15),
            (0.36, -0.18),
            (0.36, -0.21),
            (0.36, -0.24),
            (0.36, -0.27),
            (0.36, -0.30),
        ]

        # path_of_poses = self.convert_to_nav_msg(path_array)
        # self.send_path.publish(path_of_poses)
        # self.get_logger().info(f"published path! \n{path_of_poses}")

        goal = PathAction.Goal()
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.header.frame_id = self.frame
        goal.poses = self.convert_to_nav_msg(path_array)

        self._client.wait_for_server()

        self.get_logger().info(f"sending path with {len(goal.poses)} points")

        future = self._client.send_goal_async(goal, feedback_callback=self.feedback_cb)

        future.add_done_callback(self.goal_response_cb)

    def goal_response_cb(self, future):
        goal_handle = future.result()

        if not goal_handle.accepted:
            self.get_logger().error("path goal rejected")
            self.done = True
            return

        self.get_logger().info("path goal accepted")
        goal_handle.get_result_async().add_done_callback(self.result_cb)

    def result_cb(self, future):
        result = future.result().result
        self.get_logger().info(f"path finished")
        self.done = True

    def feedback_cb(self, feedback_msg):
        percent = feedback_msg.feedback.percent_done
        self.get_logger().info(f"path progress: {percent:.0f}%")


def main(args=None):
    rclpy.init(args=args)
    node = PathGenerator(0, 0, 0, "odom")
    try:
        node.generate_path()

        while not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
