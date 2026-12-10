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
from rclpy.executors import ExternalShutdownException
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time

from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
import tf2_geometry_msgs  # noqa: F401  registers PoseStamped with Buffer.transform

from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import String

from point import Point
from drive_methods import Drive, DriveConfig, GoToCmd
from motion_profile import S_Curve
from path_method import PathFollower, WaypointPlanner

from rclpy.action import ActionServer, CancelResponse
from control_tb.action import PathAction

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
        self._start: Point | None = None

        self._state = State.IDLE
        self._last_state = State.IDLE

        self._lock = threading.RLock()

        self._active_goal = None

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
                MAX_CORNER_ACCEL=parms(
                    "MAX_CORNER_ACCEL", default_conf.MAX_CORNER_ACCEL
                )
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
            movement_type=GoToCmd.REVERSE_P_DRIVE,
        )

        self.lin_profile = S_Curve(
            self._MAX_LIN_SPEED,
            max_accel=parms("LIN_ACCEL", 1.0).value,
            max_jerk=parms("LIN_JERK", 8.0).value,
        )
        self.ang_profile = S_Curve(
            self._MAX_ANG_SPEED,
            max_accel=parms("ANG_ACCEL", 12.0).value,
            max_jerk=parms("ANG_JERK", 100.0).value,
        )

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
        self._pub_path = self.create_publisher(Path, "/nav_path/display_path", 10)

        # --- Actoins ---
        self._action_server = ActionServer(
            self,
            PathAction,
            "pathaction",
            self.execute_cb,
            cancel_callback=lambda x: CancelResponse.ACCEPT,
            callback_group=self._cb_group,
        )
        # --- TF ---
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self.follow_method.set_tf_buffer(self._tf_buffer)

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

    def _start_path(self, poses: list[PoseStamped], goal_handle=None) -> bool:
        with self._lock:
            if not self.follow_method.set_path(poses):
                return False
            self._active_goal = goal_handle
            self.drive.reset()
            self._start = self.pose
            self.set_state(State.SET_POINT)
        return True

    def _handle_path_cb(self, path: Path) -> None:
        """
        A callback function that handles iterating through a path.

        Args:
            path (Path): The path that the robot will drive.
        """
        self.get_logger().info("path received")

        if not self._start_path(list(path.poses)):
            self.get_logger().error("Dropping path")

    def _go_to_cb(self, msg: PoseStamped) -> None:
        """
        Drives to a single pose.

        Args:
            msg (PoseStamped): The target or "goal" pose.
        """
        self._start_path([msg])

    def execute_cb(self, goal_handle):

        self.get_logger().info("following path...")

        result = PathAction.Result()
        result.done = False

        if not self._start_path(list(goal_handle.request.poses), goal_handle):
            self.get_logger().error("Dropping path")
            goal_handle.abort()
            return result

        # feedback
        feedback = PathAction.Feedback()
        while self._state is not State.IDLE and self._active_goal is goal_handle:
            if goal_handle.is_cancel_requested:
                with self._lock:
                    # don't stop a newer path that has already taken over
                    if self._active_goal is goal_handle:
                        self._reset()
                goal_handle.canceled()
                return result

            feedback.percent_done = self.follow_method.get_progress()
            goal_handle.publish_feedback(feedback)
            time.sleep(0.25)

        if self._active_goal is not goal_handle:
            goal_handle.abort()
            return result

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

    def _publish_path(self, points: list[Point]) -> None:
        """shows the corrected path in rviz, points are in the odom frame"""
        msg = Path()
        msg.header.frame_id = "odom"
        msg.header.stamp = self.get_clock().now().to_msg()
        for point in points:
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x = point.x
            pose.pose.position.y = point.y
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        self._pub_path.publish(msg)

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

        moved = self.follow_method.take_moved_path()
        if moved:
            self._publish_path(moved)

        if target is None:
            self._reset()
            return

        final = self.follow_method.final
        if final is None:
            self._reset()
            return

        if self._start is None:
            self._start = pose

        if self.drive.done():
            self.drive.start(pose, self._start, final)
        else:
            self.drive.set_end(final)

        if final.is_close(pose, pos_threshold=self._GOAL_END_DIST, yaw_threshold=-1):
            self._reset()
            return

        lin, ang, done = self.drive.update_tick(pose, target)

        lin = self.lin_profile.update(lin, self._PERIOD)
        ang = self.ang_profile.update(ang, self._PERIOD)

        self._send_speed(lin, ang)


# === Main ====================================================================
def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

    # add node, should also be looking at executors...
    # TODO: what is executors
    node = Controller()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        # spin the executor
        executor.spin()

    except (KeyboardInterrupt, ExternalShutdownException):  # when 'ctrl + C' is pressed
        pass
    finally:
        # shutdown() and destroy_node() when the code is exited w/ ctl + c
        if rclpy.ok():
            node._reset()

        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
