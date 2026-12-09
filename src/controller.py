#!/usr/bin/env python3
"""
controller.py

RBE3002 controller node for operating the turtle bots, this will have the
be able to do the following
for difrentinal drive bot

Author: Sam Duckett & Nevin Kingsview
"""

# ### Imports #################################################################
import threading
from enum import Enum, auto

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time

from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
import tf2_geometry_msgs  # noqa: F401  registers PoseStamped with Buffer.transform

from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import String

from src.point import Point
from src.drive_methods import Drive, DriveConfig
from src.motion_profile import S_Curve
from src.path_method import PathFollower, PurePursuit, WaypointPlanner

from rclpy.action import ActionServer, CancelResponse
from control.action import PathAction

import time


# ### Classes #################################################################
class State(Enum):
    IDLE = auto()
    SET_POINT = auto()
    GO_TO_POINT = auto()


class Controller(Node):
    """
    node to controll robots cmd velocity,

    subscrubes to paths and point destinations and ques drive speeds

    uses waypoint path following to go point to point

    point to point is done with following methods:
        Tunr point | smoth
        Turn pont turn | smooth
        ICC
        P-Drive
        ICC | P-Drive w/ turn when yaw error large
    """

    # === Init ================================================================
    # --- Class vars ----------------------------------------------------------
    def _init_vars(self):
        self.pose: Point | None = None
        self._final: Point | None = None
        self._start: Point | None = None

        self._state = State.IDLE
        self._last_state = State.IDLE

        self._lock = threading.RLock()

    def _init_parms(self):
        parms = self.declare_parameter

        self._PERIOD: float = parms("PERIOD", 0.05).get_parameter_value().double_value
        self._MAX_LIN_SPEED: float = (
            parms("MAX_LIN_SPEED", 0.22).get_parameter_value().double_value
        )
        self._MAX_ANG_SPEED: float = (
            parms("MAX_ANG_SPEED", 2.8).get_parameter_value().double_value
        )

        self._GOAL_END_DIST: float = (
            parms("GOAL_END_DIST", 0.05).get_parameter_value().double_value
        )

        default_conf = DriveConfig
        self.follow_method: PathFollower = WaypointPlanner(logger=self.get_logger())
        self.drive = Drive(
            config=DriveConfig(
                MAX_LIN_SPEED=self._MAX_LIN_SPEED,
                MAX_ANG_SPEED=self._MAX_ANG_SPEED,
                MIN_LIN_SPEED=parms("MIN_LIN_SPEED", default_conf.MIN_LIN_SPEED)
                .get_parameter_value()
                .double_value,
                MIN_ANG_SPEED=parms("MIN_ANG_SPEED", default_conf.MIN_ANG_SPEED)
                .get_parameter_value()
                .double_value,
                ACC_SIZE=parms("ACC_SIZE", default_conf.ACC_SIZE)
                .get_parameter_value()
                .double_value,
                K_RHO=parms("K_RHO", default_conf.K_RHO)
                .get_parameter_value()
                .double_value,
                K_ALPHA=parms("K_ALPHA", default_conf.K_ALPHA)
                .get_parameter_value()
                .double_value,
                DEST_THRESHOLD=parms("DEST_THRESHOLD", default_conf.DEST_THRESHOLD)
                .get_parameter_value()
                .double_value,
                PAST_THRESHOLD=parms("PAST_THRESHOLD", default_conf.PAST_THRESHOLD)
                .get_parameter_value()
                .double_value,
                DEST_FAR_THRESHOLD=parms(
                    "DEST_FAR_THRESHOLD", default_conf.DEST_FAR_THRESHOLD
                )
                .get_parameter_value()
                .double_value,
                TURN_THRESHOLD=parms("TURN_THRESHOLD", default_conf.TURN_THRESHOLD)
                .get_parameter_value()
                .double_value,
                TURN_WIDE_THRESHOLD=parms(
                    "TURN_WIDE_THRESHOLD", default_conf.TURN_WIDE_THRESHOLD
                )
                .get_parameter_value()
                .double_value,
                SMOOTH_TURN_KP=parms(
                    "SMOOTH_TURN_KP", float(default_conf.SMOOTH_TURN_KP)
                )
                .get_parameter_value()
                .double_value,
                SMOOTH_TURN_FEEDFORWARD=parms(
                    "SMOOTH_TURN_FEEDFORWARD", default_conf.SMOOTH_TURN_FEEDFORWARD
                )
                .get_parameter_value()
                .double_value,
            ),
            logger=self.get_logger(),
        )

        self.lin_profile = S_Curve(self._MAX_LIN_SPEED, max_accel=0.8, max_jerk=3.5)
        self.ang_profile = S_Curve(self._MAX_ANG_SPEED, max_accel=6.0, max_jerk=30.0)

    def _init_ros(self):
        self._cb_group = ReentrantCallbackGroup()

        # --- Subscribers ---
        self.create_subscription(
            Odometry,
            "/odom",
            self._update_odometry_cb,
            10,
            callback_group=self._cb_group,
        )
        self.create_subscription(
            Path,
            "/nav_path",
            self._handle_path_cb,
            10,
            callback_group=self._cb_group,
        )
        # self.create_subscription(
        #     PoseStamped, "/move_base_simple/goal", self._go_to_cb, 10,
        #     callback_group=self._cb_group,
        # )

        # --- Publishers ---
        self._pub_cmd_vel = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self._pub_state = self.create_publisher(String, "/controller/state", 10)

        # --- Actoins ---
        self._action_server = ActionServer(
            self,
            PathAction,
            "pathaction",
            self.execute_cb,
            cancel_callback=lambda x: CancelResponse.ACCEPT,
        )
        # --- TF ---
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # --- Timer ---
        self._timer = self.create_timer(
            self._PERIOD, self._main_tick, callback_group=self._cb_group
        )

    def __init__(self):
        # Initialize node, with name 'controller'
        super().__init__("controller")

        # init helper methods
        self._init_vars()
        self._init_parms()
        self._init_ros()

        self._pub_state.publish(String(data=self._state.name))
        self.get_logger().info("Node Started")

    # === Callbacks ===========================================================
    def _update_odometry_cb(self, msg: Odometry) -> None:
        """
        A callback that updates the current pose of the robot

        Args:
            msg (Odometry): the current odometry information

        """
        # updaets the current odom point
        self.pose = Point.from_pose(msg.pose.pose)

    def _to_odom(self, pose: PoseStamped) -> Point | None:
        if pose.header.frame_id == "odom":
            return Point.from_pose(pose.pose)

        pose.header.stamp = Time().to_msg()
        try:
            out = self._tf_buffer.transform(pose, "odom", Duration(seconds=1))
        except Exception as e:
            self.get_logger().error(f"Could not transform pose to odom: {e}")
            return None

        return Point.from_pose(out.pose)  # type: ignore

    def _start_path(self, pts: list[Point]) -> None:
        with self._lock:
            self.follow_method.set_path(pts)
            self.drive.reset()
            self._final = pts[-1]
            self._start = self.pose
            if self.follow_method.has_path():
                self.set_state(State.SET_POINT)
            else:
                self._reset()

    def _handle_path_cb(self, path: Path) -> None:
        """
        A callback function that handles iterating through a path.

        Args:
            path (Path): The path that the robot will drive.
        """
        self.get_logger().info("path received")

        pts = []
        for pose in path.poses:
            pt = self._to_odom(pose)
            if pt is None:
                self.get_logger().error("Dropping path: transform failed")
                return
            pts.append(pt)

        if len(pts) < 1 or pts is None:
            self.get_logger().error("Dropping path: no start and end")
            return

        self._start_path(pts)

    def _go_to_cb(self, msg: PoseStamped) -> None:
        """
        Drives to a single pose.

        Args:
            msg (PoseStamped): The target or "goal" pose.
        """
        pt = self._to_odom(msg)
        if pt is not None:
            self._start_path([pt])

    def execute_cb(self, goal_handle):

        self.get_logger().info("following path...")

        result = PathAction.Result()
        request = goal_handle.request

        def exit():
            goal_handle.abort()
            result.done = False
            return result

        # add path part
        pts = []
        for pose in request.poses:
            pt = self._to_odom(pose)

            if pt is None:
                self.get_logger().error("Dropping path: transform failed")
                return exit()

            pts.append(pt)

        if len(pts) < 1 or pts is None:
            self.get_logger().error("Dropping path: no start and end")
            return exit()

        self._start_path(pts)

        # feedback
        feedback = PathAction.Feedback()
        while self._state is not State.IDLE:
            if goal_handle.is_cancel_requested:
                # self._reset()
                goal_handle.canceled()
                return result

            feedback.percent_done = self.follow_method.get_progress()
            goal_handle.publish_feedback(feedback)
            time.sleep(0.25)

        feedback.percent_done = 100.0
        goal_handle.publish_feedback(feedback)

        goal_handle.succeed()
        result.done = True
        return result

    # === Control =============================================================
    def _send_speed(self, linear_speed: float, angular_speed: float) -> None:
        """
        Sends speed to the /cmd_vel topic, which runs the turtlebot motors.

        Args:
            linear_speed        (float [m/s])   The forward linear speed.
            param angular_speed (float [rad/s]) The angular speed for rotating around the body center.
        """
        # self.get_logger().debug(
        #     f"lin speed: {(linear_speed)} angular_speed: {(angular_speed)}"
        # )
        self.drive.update_curent_speed(linear_speed)
        # --- create message ----------
        msg = TwistStamped()

        # --- add timestamp -----------
        msg.header.stamp = self.get_clock().now().to_msg()

        # --- add linier speed --------
        msg.twist.linear.x = linear_speed
        msg.twist.linear.y = 0.0
        msg.twist.linear.z = 0.0

        # --- add angular speed -------
        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = angular_speed

        # --- Publishes drive cmd -----
        self._pub_cmd_vel.publish(msg)

    def stop_cmd(self):
        """ """
        # sends stop speed
        self._send_speed(0.0, 0.0)

    def _reset(self) -> None:
        with self._lock:
            self.follow_method.clear()
            self.drive.reset()
            self._final = None
            self._start = None
            self.lin_profile.reset()
            self.ang_profile.reset()
            self.stop_cmd()
            self.set_state(State.IDLE)

    # === States ==============================================================
    def set_state(self, state: State) -> None:
        """
        Changes the state and publishes the changed state

        Args:
            state (State): the state to transition to
        """
        if self._state is state:
            return

        self.get_logger().info(f"State: {self._state.name} -> {state.name}")

        self._last_state = self._state
        self._state = state

        self._pub_state.publish(String(data=state.name))

    def _main_tick(self) -> None:
        """
        main tick, runs the current state
        - IDLE: wait for a path
        - SET_POINT: hand over to the path follower
        - GO_TO_POINT: run the movement
        """
        if self.pose is None:
            self.get_logger().error("Pose is None", throttle_duration_sec=1)
            return

        with self._lock:
            match self._state:
                case State.IDLE:
                    if self.follow_method.has_path():
                        self.set_state(State.SET_POINT)

                case State.SET_POINT:
                    self.set_state(State.GO_TO_POINT)

                case State.GO_TO_POINT:
                    self._movement_tick()

    def _movement_tick(self) -> None:
        """
        ticks the movement
        - checks if the state is still go to point
        - gets the move and check
        - checks the check
        - moves
        """

        if self.pose is None:
            self.get_logger().error("Pose is None")
            return
        else:
            pose: Point = self.pose

        target = self.follow_method.next_pose(pose)
        if target is None:
            self._reset()
            return

        if self._final is not None and self._start is not None:
            self.drive.start(pose, self._start, self._final)
        else:
            self.get_logger().error("No final pose set or no fileal pose")
            return

        if self._final.is_close(
            self.pose, pos_threshold=self._GOAL_END_DIST, yaw_threshold=-1
        ):
            self._reset()
            return

        lin, ang, done = self.drive.update_tick(pose, target)

        lin = self.lin_profile.update(lin, self._PERIOD)
        ang = self.ang_profile.update(ang, self._PERIOD)

        self._send_speed(lin, ang)


# === Main ====================================================================
def main(args=None):
    rclpy.init(args=args)

    # add node, should also be looking at executors...
    # TODO: what is executors
    node = Controller()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        # spin the executor
        executor.spin()

    except KeyboardInterrupt:  # when 'ctrl + C' is pressed
        node.get_logger().info("User stopped: shutting down")
    finally:
        # shutdown() and destroy_node() when the code is exited w/ ctl + c
        node.stop_cmd()

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
