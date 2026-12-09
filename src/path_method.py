import math

from rclpy.impl.rcutils_logger import RcutilsLogger

from src.point import Point


class PathFollower:
    def __init__(
        self,
        goal_tolerance: float = 0.03,
        logger: RcutilsLogger | None = None,
    ):
        if logger is None:
            raise ValueError(f"needs a logger")

        self.log = logger
        self.goal_tolerance = goal_tolerance

        self._path: list[Point] = []

        self._progress = 1
        self._path_lengths = 1

    def get_progress(self):
        if not self._path_lengths:
            return 0.0

        return 100.0 * self._progress / self._path_lengths

    # === Path ================================================================
    def set_path(self, points: list[Point]) -> None:
        self._path = list(points)
        self._new_path_cb()

        self._path_lengths = len(self._path)
        self._progress = 0

        self.log.info(f"New Parh set of length: {len(self._path)}")

    def clear(self) -> None:
        self._path = []
        self._new_path_cb()

    def has_path(self) -> bool:
        return len(self._path) > 0

    def finished(self, pose: Point) -> bool:
        return not self._path or pose.distance_to(self._path[-1]) <= self.goal_tolerance

    def is_last(self, point: Point) -> bool:
        return bool(self._path) and point == self._path[-1]

    def _new_path_cb(self) -> None:
        return None

    # === Following ===========================================================
    def next_pose(self, pose: Point) -> Point | None:
        return None


class WaypointPlanner(PathFollower):
    def __init__(
        self,
        logger: RcutilsLogger | None = None,
        far_threshold: float = 0.10,
        goal_tolerance: float = 0.03,
    ):
        super().__init__(goal_tolerance=goal_tolerance, logger=logger)

        self.far_threshold = far_threshold

        self._idx = 0

    def _new_path_cb(self) -> None:
        self._idx = 0

    def add(self, point: Point) -> None:
        self._path.append(point)

    # === Following ===========================================================
    def next_pose(self, pose: Point) -> Point | None:
        if not self._path:
            return None

        # advance past any waypoint we've reached OR already passed
        while self._idx < len(self._path) - 1:
            a = self._path[self._idx]
            b = self._path[self._idx + 1]

            # > 0 means the robot is already beyond `a`, measured along a -> b
            passed = (pose.x - a.x) * (b.x - a.x) + (pose.y - a.y) * (b.y - a.y) > 0.0

            if passed or pose.distance_to(a) < self.far_threshold:
                self._idx += 1
                self._progress += 1
            else:
                break

        return self._path[self._idx]

    def finished(self, pose: Point) -> bool:
        if not self._path or self._idx < len(self._path) - 1:
            return False
        return super().finished(pose)


class PurePursuit(PathFollower):
    pass
