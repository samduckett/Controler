from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
from rclpy.impl.rcutils_logger import RcutilsLogger

from point import Point, wrap


class GoalCheck(Enum):
    AT_DISTANCE = auto()
    AT_DISTANCE_FAR = auto()
    AT_ROTATION = auto()
    AT_WIDE_ROTATION = auto()
    AT_DISTANCE_AND_ROTATION = auto()
    PASS_X = auto()


class GoToCmd(Enum):
    TURN_MOVE = auto()
    TURN_MOVE_SMOOTH = auto()
    TURN_MOVE_TURN = auto()
    TURN_MOVE_TURN_SMOOTH = auto()
    ICC = auto()
    TURN_ICC = auto()
    P_DRIVE = auto()
    TURN_P_DRIVE = auto()
    REVERSE_P_DRIVE = auto()
    TURN_P_DRIVE2 = auto()
    REVERSE_P_DRIVE2 = auto()


@dataclass
class DriveConfig:
    MAX_LIN_SPEED: float = 0.1
    MAX_ANG_SPEED: float = 1.0
    MIN_LIN_SPEED: float = 0.023
    MIN_ANG_SPEED: float = 0.2
    ACC_SIZE: float = 0.1
    K_RHO: float = 0.5
    K_ALPHA: float = 2.0
    
    MAX_CORNER_ACCEL: float = 0.18

    DEST_THRESHOLD: float = 0.03
    PAST_THRESHOLD: float = -0.05
    DEST_FAR_THRESHOLD: float = 0.10
    TURN_THRESHOLD: float = 0.04
    TURN_WIDE_THRESHOLD: float = 0.9

    SMOOTH_TURN_KP: float = 1
    SMOOTH_TURN_FEEDFORWARD: float = 0.5


    KP_TURN: float = 8.0
    KP_HEADING: float = 3.0

    def __str__(self):
        return (
            "DriveConfig:\n"
            f"  MAX_LIN_SPEED={self.MAX_LIN_SPEED}\n"
            f"  MAX_ANG_SPEED={self.MAX_ANG_SPEED}\n"
            f"  MIN_LIN_SPEED={self.MIN_LIN_SPEED}\n"
            f"  DEST_THRESHOLD={self.DEST_THRESHOLD}\n"
            f"  PAST_THRESHOLD={self.PAST_THRESHOLD}\n"
            f"  DEST_FAR_THRESHOLD={self.DEST_FAR_THRESHOLD}\n"
            f"  TURN_THRESHOLD={self.TURN_THRESHOLD}\n"
            f"  TURN_WIDE_THRESHOLD={self.TURN_WIDE_THRESHOLD}\n"
            f"  ACC_SIZE={self.ACC_SIZE}\n"
        )


class Drive:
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
    def __init__(
        self,
        config: DriveConfig | None = None,
        movement_type: GoToCmd = GoToCmd.TURN_P_DRIVE,
        logger: RcutilsLogger | None = None,
    ):
        """
        inits the class vars
        - points
        - step sequance
        - states
        """
        if logger is not None:
            self.log = logger
        else:
            raise Warning("No Logger Detected")

        if config is None:
            self.config: DriveConfig = DriveConfig()
        else:
            self.config: DriveConfig = config

        self.log.info(str(self.config))

        # --- Points ------------------
        self._final = Point()
        self._end = Point()
        self.target = Point()

        self._step_idx: int = 0
        self._done = True

        self._init_checker()
        self._init_steper()

        self.set_movement(movement_type)

        self._start_speed = 0
        self._start = Point()

        self._reversing = False

    # --- Movement Checker ----------------------------------------------------
    def _init_checker(self):
        """
        inits the movment checker
        - checks
        - setting targets
        - go to cmd dict
        """
        # --- Checks ------------------
        self.CHECKS = {
            GoalCheck.AT_DISTANCE: lambda point: point.is_close(
                self.target, self.config.DEST_THRESHOLD, -1
            ),
            GoalCheck.AT_DISTANCE_FAR: lambda point: point.is_close(
                self.target, self.config.DEST_FAR_THRESHOLD, -1
            ),
            GoalCheck.AT_ROTATION: lambda point: point.is_close(
                self.target, -1, self.config.TURN_THRESHOLD
            ),
            GoalCheck.AT_WIDE_ROTATION: lambda point: point.is_close(
                self.target, -1, self.config.TURN_WIDE_THRESHOLD
            ),
            GoalCheck.AT_DISTANCE_AND_ROTATION: lambda point: point.is_close(
                self.target, self.config.DEST_THRESHOLD, self.config.TURN_THRESHOLD
            ),
            GoalCheck.PASS_X: lambda point: (
                (-1.0 if self._reversing else 1.0)
                * point.forward_distance_to(self.target)
                <= self.config.PAST_THRESHOLD
            ),
        }

    def _init_steper(self):
        # --- Set target --------------
        def _aim_at_goal(pose: Point) -> None:
            self.target = Point(
                self._final.x, self._final.y, pose.heading_to(self._final)
            )

        def _aim_at_goal_flip(pose: Point) -> None:
            heading = pose.heading_to(self._final)
            self._update_direction(wrap(heading - pose.yaw))
            if self._reversing:
                heading = wrap(heading + np.pi)
            self.target = Point(self._final.x, self._final.y, heading)

        def _set_goal_xy(pose: Point) -> None:
            self.target = Point(self._final.x, self._final.y, self.target.yaw)

        def _set_goal_yaw(pose: Point) -> None:
            self.target = self.target.with_yaw(self._final.yaw)

        def _set_goal_pose(pose: Point) -> None:
            self.target = self._final

        # --- Go to cmd types ---------
        self.GO_TO_CMD = {
            GoToCmd.TURN_MOVE: [
                (self.turn, GoalCheck.AT_ROTATION, _aim_at_goal),
                (self.line, GoalCheck.AT_DISTANCE, _set_goal_xy),
            ],
            GoToCmd.TURN_MOVE_SMOOTH: [
                (self.smooth_turn, GoalCheck.AT_ROTATION, _aim_at_goal),
                (self.smooth_line, GoalCheck.AT_DISTANCE, _set_goal_xy),
            ],
            GoToCmd.TURN_MOVE_TURN: [
                (self.turn, GoalCheck.AT_ROTATION, _aim_at_goal),
                (self.line, GoalCheck.AT_DISTANCE, _set_goal_xy),
                (self.turn, GoalCheck.AT_ROTATION, _set_goal_yaw),
            ],
            GoToCmd.TURN_MOVE_TURN_SMOOTH: [
                (self.smooth_turn, GoalCheck.AT_ROTATION, _aim_at_goal),
                (self.smooth_line, GoalCheck.AT_DISTANCE, _set_goal_xy),
                (self.smooth_turn, GoalCheck.AT_ROTATION, _set_goal_yaw),
            ],
            GoToCmd.ICC: [
                (self.icc_drive, GoalCheck.AT_DISTANCE, _set_goal_pose),
            ],
            GoToCmd.TURN_ICC: [
                (self.smooth_turn, GoalCheck.AT_WIDE_ROTATION, _aim_at_goal),
                (self.icc_drive, GoalCheck.AT_DISTANCE, _set_goal_pose),
            ],
            GoToCmd.P_DRIVE: [
                (
                    self.p_drive,
                    GoalCheck.AT_DISTANCE_AND_ROTATION,
                    _set_goal_pose,
                ),
            ],
            GoToCmd.REVERSE_P_DRIVE: [
                (self.smooth_turn, GoalCheck.AT_WIDE_ROTATION, _aim_at_goal_flip),
                (
                    lambda point: self.p_drive(point, reverse=True),
                    GoalCheck.AT_DISTANCE,
                    _set_goal_pose,
                ),
            ],
            GoToCmd.TURN_P_DRIVE: [
                (self.smooth_turn, GoalCheck.AT_WIDE_ROTATION, _aim_at_goal),
                (
                    self.p_drive,
                    GoalCheck.AT_DISTANCE,
                    _set_goal_pose,
                ),
            ],
            GoToCmd.TURN_P_DRIVE2: [
                (self.smooth_turn, GoalCheck.AT_WIDE_ROTATION, _aim_at_goal),
                (self.p_drive_2, GoalCheck.AT_DISTANCE, _set_goal_pose),
            ],
            GoToCmd.REVERSE_P_DRIVE2: [
                (self.smooth_turn, GoalCheck.AT_WIDE_ROTATION, _aim_at_goal_flip),
                (lambda point: self.p_drive_2(point, revers=True), GoalCheck.AT_DISTANCE, _set_goal_pose),
            ],
        }

    def _update_direction(self, heading_err: float) -> None:
        if abs(heading_err) > np.radians(110):
            self._reversing = True
        elif abs(heading_err) < np.radians(70):
            self._reversing = False

    def set_movement(self, movement: GoToCmd) -> None:
        if movement != GoToCmd.REVERSE_P_DRIVE:
            self._reversing = False
        self.movement = movement
        self._steps = self.GO_TO_CMD[movement]

    def update_curent_speed(self, curent_speed):
        self._start_speed = abs(curent_speed)

    # === Movements ===========================================================
    def start(self, pose: Point, start: Point, final: Point) -> None:
        self._start = start
        self._final = final
        self._end = final

        self.target = pose
        self._step_idx = 0
        self._done = False
        self._steps[0][2](pose)

    def set_end(self, end: Point) -> None:
        self._end = end

    def reset(self) -> None:
        self._done = True
        self._step_idx = 0
        self._final = Point()
        self.target = Point()

    def done(self) -> bool:
        return self._done

    def update_tick(
        self, curr_pose: Point, goal_pose: Point | None = None
    ) -> tuple[float, float, bool]:
        """
        ticks the movement
        - checks if the state is still go to point
        - gets the move and check
        - checks the check
        - moves

        Args:
            curr_pose (Point): the curent pose of the robot
            goal_pose ()
        returns:
            (linner speed, anguler speeed, is_done)
        """
        if self._done:
            return 0.0, 0.0, True

        if goal_pose is not None and not goal_pose.is_close(self._final):
            self._final = goal_pose
            self._steps[self._step_idx][2](curr_pose)

        move, check, _ = self._steps[self._step_idx]

        self.log.info(
            f"dist {curr_pose.distance_to(self.target):.3f}, "
            f"yaw err {curr_pose.yaw_error_to(self.target):.3f}",
            throttle_duration_sec=0.5,
        )

        # checks the check
        check_passed = False

        if self.CHECKS[check](curr_pose):
            check_passed = True
            self.log.info("finished movement part")

        elif move not in [self.turn, self.smooth_turn] and self.CHECKS[
            GoalCheck.PASS_X
        ](curr_pose):
            check_passed = True
            self.log.warning("passed x and missed point")

        if check_passed:
            self._step_idx += 1

            if self._step_idx >= len(self._steps):
                self._done = True
                self._step_idx = len(self._steps) - 1
                return 0.0, 0.0, True

            move, _, set_targets = self._steps[self._step_idx]
            set_targets(curr_pose)

        lin, ang = move(curr_pose)

        lin, ang = self._send_acc_speed(lin, ang, curr_pose)

        return lin, ang, False

    def _send_acc_speed(self, linear_speed: float, angular_speed: float, curr_pose):
        """ """
        pose = curr_pose
        start = self._start
        end = self._end

        low_speed = self.config.MIN_LIN_SPEED
        max_speed = self.config.MAX_LIN_SPEED

        start_speed = min(max(low_speed, self._start_speed), max_speed)

        limit = self.config.MAX_LIN_SPEED

        if self._start.is_close(pose, self.config.ACC_SIZE, -1):
            limit = min(
                start_speed
                + (max_speed - low_speed)
                * start.distance_to(pose)
                / self.config.ACC_SIZE,
                limit,
            )

        if pose.is_close(end, self.config.ACC_SIZE, -1):
            limit = min(
                low_speed
                + (max_speed - low_speed)
                * pose.distance_to(end)
                / self.config.ACC_SIZE,
                limit,
            )
        _linear_speed = linear_speed
        if limit is not None and abs(_linear_speed) > limit:
            _linear_speed *= limit / abs(_linear_speed)

        return (_linear_speed, angular_speed)

    # === Move cmds ===========================================================
    def line(self, pose: Point) -> tuple[float, float]:
        """
        **NOT BLOCKING**, drives the robot in a straight line with constant speed.

        Args:
            distance     (float [m])    The distance to cover.
            linear_speed (float [m/s])  The maximum forward linear speed.
        """
        # set speed
        return (self.config.MAX_LIN_SPEED, 0.0)

    def smooth_line(self, pose: Point) -> tuple[float, float]:
        """
        **NOT BLOCKING** Smoothly drives the robot in a straight line by regulating its speed.

        Args:
            distance     (float [m])    The distance to cover.
            linear_speed (float [m/s])  The maximum forward linear speed.
        """
        # calc speed
        err = pose.distance_to(self.target)

        # set speed
        return (
            float(
                min(
                    self.config.MAX_LIN_SPEED, max(self.config.MIN_LIN_SPEED, 1.0 * err)
                )
            ),
            0.0,
        )

    def turn(self, pose: Point) -> tuple[float, float]:
        """
        **NOT BLOCKING**, Rotates the robot around the body center by the given angle.

        Args:
            angle         (float [rad])     The distance to cover.
            angular_speed (float [rad/s])   The angular speed.
        """
        # calc speed
        err = pose.yaw_error_to(self.target)

        # set speed
        return (0.0, float(np.copysign(self.config.MAX_ANG_SPEED, err)))

    def smooth_turn(self, pose: Point) -> tuple[float, float]:
        """
        **NOT BLOCKING**, Rotates the robot around the body center by the given angle.

        Args:
            angle         (float [rad])     The distance to cover.
            angular_speed (float [rad/s])   The angular speed.
        """
        # calc speed
        err = pose.yaw_error_to(self.target)
        speed = min(
            self.config.MAX_ANG_SPEED,
            max(
                self.config.MIN_ANG_SPEED,
                self.config.SMOOTH_TURN_KP * abs(err)
                + self.config.SMOOTH_TURN_FEEDFORWARD,
            ),
        )

        # set speed
        return (0.0, float(np.copysign(speed, err)))

    def icc_drive(self, pose: Point) -> tuple[float, float]:
        """
        **NOT BLOCKING**, Drives the robot using the Instantaneous Center of Curvature (ICC) method.

        Reads:
            self.px, self.py, self.yaw      Current robot pose via Odometry
            self.mi_x, self.mi_y, self.mi_yaw      Target pose
        """
        k_rho = self.config.K_RHO
        min_lin_speed = self.config.MIN_LIN_SPEED

        target = self.target
        rho = pose.distance_to(target)

        # angle from robot heading to target
        alpha = wrap(pose.heading_to(target) - pose.yaw)

        # arc through robot and target
        curve = 2.0 * (float(np.sin(alpha)) / rho)

        # slow down near goal
        lin = min(self.config.MAX_LIN_SPEED, max(min_lin_speed, k_rho * rho))
        # limit linear speed based on curvature to guard against max angular speed
        if abs(curve) > 1e-9:
            lin = min(lin, self.config.MAX_ANG_SPEED / abs(curve))

        return (lin, curve * lin)

    def p_drive(self, pose: Point, reverse=False) -> tuple[float, float]:
        """
        **NOT BLOCKING**, Drives the robot using the Proportional (P) control method.
        Reads:
            self.px, self.py, self.yaw              Current robot pose via Odometry
            self.mi_x, self.mi_y, self.mi_yaw       Target pose
        """
        target = self.target
        rho = pose.distance_to(target)

        # find err between current yaw and direction to target
        alpha = wrap(pose.heading_to(target) - pose.yaw)

        if reverse:
            self._update_direction(alpha)
        backwards = reverse and self._reversing
        if backwards:
            alpha = wrap(alpha - np.pi)

        if abs(alpha) > self.config.TURN_WIDE_THRESHOLD:
            speed = min(
                self.config.MAX_ANG_SPEED,
                max(self.config.MIN_ANG_SPEED, 0.5 * abs(alpha)),
            )
            return (0.0, float(np.copysign(speed, alpha)))

        # linear speed from distance to target, slowing near the goal
        lin = self.config.MAX_LIN_SPEED * max(0.0, float(np.cos(alpha)))
        if backwards:
            lin = -lin

        # calc angular speed based on the angle error
        ang = float(
            np.clip(
                self.config.K_ALPHA * alpha,
                -self.config.MAX_ANG_SPEED,
                self.config.MAX_ANG_SPEED,
            )
        )

        if abs(ang) > 1e-6:
            limit = self.config.MAX_CORNER_ACCEL / abs(ang)
            lin = float(np.clip(lin, -limit, limit))

        return (lin, ang)

    def p_drive_2(self, pose: Point, revers=False) -> tuple[float, float]:
        """
        **NOT BLOCKING**, P line following from self.start to self.target.
        """
        
        start, target = self._start, self.target
        rev = self._reversing and revers

        line_yaw = start.heading_to(target)
        dx, dy = pose.x - start.x, pose.y - start.y
        cte = -np.sin(line_yaw) * dx + np.cos(line_yaw) * dy   # + = left of line

        heading_err = wrap(line_yaw - pose.yaw)
        if rev:
            heading_err = wrap(heading_err - np.pi)

        lin = -self.config.MAX_LIN_SPEED if rev else self.config.MAX_LIN_SPEED
        ang = -self.config.KP_TURN * cte + self.config.KP_HEADING * heading_err
        ang = float(np.clip(ang, -self.config.MAX_ANG_SPEED, self.config.MAX_ANG_SPEED))

        return (lin, ang)