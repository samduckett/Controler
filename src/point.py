# --- Main Ros Imports ----------------

# --- tf2 library Imports -------------


# --- Numpy Imports -------------------
import numpy as np

from dataclasses import dataclass, replace
import math


def wrap(a: float) -> float:
    """
    Wrap an angle to [-pi:pi rad]

    Args:
        a (float): angle that gets wraped

    Returns:
        (float [-pi:pi rad]) the signed wrap agnle"""
    return float(np.arctan2(np.sin(a), np.cos(a)))


@dataclass(frozen=True)
class Point:
    """
    A 2D pose: position [m] and heading [rad].

    this class will be able to take points ros2 geometry mesgs

    caculate the distance from a point to another pont, the heading to a point
    and the yaw error, with ability to add more
    """

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    IS_CLOSE_POS_THRESHOLD = 0.000001
    IS_CLOSE_YAW_THRESHOLD = 0.000001

    def __iter__(self):
        yield self.x
        yield self.y
        yield self.yaw

    @classmethod
    def from_pose(cls, pose) -> "Point":
        """
        Build from a geometry_msgs/Pose.

        Args:
            pose (Pose): a geometry_msgs/Pose

        Returns:
            (Point) current point
        """
        q = pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        return cls(pose.position.x, pose.position.y, float(yaw))

    def with_yaw(self, yaw: float) -> "Point":
        """
        sets the yaw of a pose

        Args:
            yaw (float [rad]): the yaw of point
        """
        return replace(self, yaw=yaw)

    def distance_to_x(self, other: "Point") -> float:
        """
        finds the distace between x

        Args:
            self (Point): initial point
            other (Point): final point

        Returns:
            (float) The distace between x
        """
        return other.x - self.x

    def distance_to_y(self, other: "Point") -> float:
        """
        finds the distace between y

        Args:
            self (Point): initial point
            other (Point): final point

        Returns:
            (float) The distace between y
        """
        return other.y - self.y

    def distance_to(self, other: "Point") -> float:
        """
        finds distance to xy point, always postive

        Args:
            self (Point): initial point
            other (Point): final point

        Returns:
            (float) distance to xy point, always postive
        """
        return float(np.hypot(self.distance_to_x(other), self.distance_to_y(other)))

    def heading_to(self, other: "Point") -> float:
        """
        finds absolute angle of the line from self to other.

        Args:
            self (Point): initial point
            other (Point): final point

        Returns:
            (float [-pi:pi rads]) absolute angle of the line from self to other.
        """
        return float(math.atan2(other.y - self.y, other.x - self.x))

    def yaw_error_to(self, other: "Point") -> float:
        """
        finds signed yaw difference to others yaw

        Args:
            self (Point): initial point
            other (Point): final point

        Returns:
            (float [-pi:pi rads]) signed yaw difference to others yaw
        """
        return wrap(other.yaw - self.yaw)

    def forward_distance_to(self, other: "Point") -> float:
        """
        Signed distance to other along this points own x axis

        Positive: other is ahead of self.
        Negative: other is behind self.

        Args:
            self (Point): initial point
            other (Point): final point

        Returns:
            (float [m]) forward component of the offset in selfs frame
        """
        dx = other.x - self.x
        dy = other.y - self.y
        return dx * float(np.cos(self.yaw)) + dy * float(np.sin(self.yaw))

    def is_close(
        self,
        other: "Point",
        pos_threshold: float = IS_CLOSE_POS_THRESHOLD,
        yaw_threshold: float = IS_CLOSE_YAW_THRESHOLD,
    ) -> bool:
        """
        checks if a points xy and yaw are with in threshold of other

        if pos_threshold or yaw_threshold is -1, it will compaire just the positive threshold
        if both are -1 it will return true

        Args:
            self (Point): initial point
            other (Point): final point

        Args (optinal):
            pos_threshold (float [m]): the distance threhold
            yaw_threshold (float [rad]): the rotatoin threhold

        Returns:
            (bool) if other is close to point
        """
        if pos_threshold == -1:
            if yaw_threshold == -1:
                return True

            return abs(self.yaw_error_to(other)) <= yaw_threshold

        if yaw_threshold == -1:
            if pos_threshold == -1:
                return True

            return self.distance_to(other) <= pos_threshold

        return (
            self.distance_to(other) <= pos_threshold
            and abs(self.yaw_error_to(other)) <= yaw_threshold
        )

    def transform_by(self, frame: "Point") -> "Point":
        return Point(
            frame.x + math.cos(frame.yaw) * self.x - math.sin(frame.yaw) * self.y,
            frame.y + math.sin(frame.yaw) * self.x + math.cos(frame.yaw) * self.y,
            wrap(self.yaw + frame.yaw),
        )
