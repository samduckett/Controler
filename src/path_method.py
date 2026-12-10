from rclpy.impl.rcutils_logger import RcutilsLogger
from types import SimpleNamespace
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped
from tf2_geometry_msgs import do_transform_pose_stamped
from tf2_ros.buffer import Buffer

from point import Point


class PathFollower:
    def __init__(
        self,
        goal_tolerance: float = 0.03,
        logger: RcutilsLogger | None = None,
        target_frame: str = "odom",
        update_threshold: float = 0.02,
    ):
        if logger is None:
            raise ValueError(f"needs a logger")

        self.log = logger
        self.goal_tolerance = goal_tolerance

        self._path: list[Point] = []

        self._progress = 1
        self._path_lengths = 1

        self._tf_buffer: Buffer | None = None
        self._target_frame = target_frame
        self._update_threshold = update_threshold

        self._set_path = []
        self._path_frame = ""
        self._path_tf: Point | None = None

        self._moved = False

    def set_tf_buffer(self, buffer: Buffer) -> None:
        self._tf_buffer = buffer

    @property
    def final(self) -> Point | None:
        return self._path[-1] if self._path else None

    def get_progress(self):
        if not self._path_lengths:
            return 0.0

        return 100.0 * self._progress / self._path_lengths

    # === Buffer ==============================================================
    def lookup_transform(self, frame: str):

        if self._tf_buffer is None:
            return None
        try:
            lookup_transform = self._tf_buffer.lookup_transform(
                self._target_frame, frame, Time()
            )

        except Exception as e:
            self.log.error(f"No transform: {e}")
            return None

        return Point.from_pose(
            SimpleNamespace(
                position=lookup_transform.transform.translation,
                orientation=lookup_transform.transform.rotation,
            )
        )

    # === Path ================================================================
    def _set(self, points: list[Point]) -> None:
        self._path = list(points)
        self._new_path_cb()

        self._path_lengths = len(self._path)
        self._progress = 0

        self.log.info(f"New Parh set of length: {len(self._path)}")

    def set_path(self, poses: list[PoseStamped]) -> bool:
        if not poses:
            self.log.error("empty path")
            return False

        frame = poses[0].header.frame_id

        points = []
        for pose in poses:
            points.append(Point.from_pose(pose.pose))

        if frame == self._target_frame:
            self._set(points)
            self._set_path = []
            self._path_frame = ""
            self._path_tf = None
            return True

        frame_tf = self.lookup_transform(frame)

        if frame_tf is None:
            return False

        points_tf = []
        for point in points:
            points_tf.append(point.transform_by(frame_tf))

        self._set(points_tf)
        self._set_path = points
        self._path_frame = frame
        self._path_tf = frame_tf

        return True

    def refresh(self) -> bool:
        if self._path_tf is None:
            return False

        new_tf = self.lookup_transform(self._path_frame)

        if new_tf is None:
            return False

        if new_tf.is_close(
            self._path_tf,
            pos_threshold=self._update_threshold,
            yaw_threshold=self._update_threshold,
        ):
            return False
        points = []
        for point in self._set_path:
            points.append(point.transform_by(new_tf))

        self.update_points(points)

        self._path_tf = new_tf
        self.log.info(f"path transform updated")
        self._moved = True
        return True

    def take_moved_path(self) -> list[Point] | None:
        if not self._moved:
            return None
        self._moved = False
        return self._path[getattr(self, "_idx", 0) :]

    def clear(self) -> None:
        self._path = []
        self._set_path = []
        self._path_frame = ""
        self._path_tf = None
        self._new_path_cb()

    def has_path(self) -> bool:
        return len(self._path) > 0

    def finished(self, pose: Point) -> bool:
        return not self._path or pose.distance_to(self._path[-1]) <= self.goal_tolerance

    def is_last(self, point: Point) -> bool:
        return bool(self._path) and point == self._path[-1]

    def _new_path_cb(self) -> None:
        return None

    def update_points(self, points: list[Point]) -> None:
        if len(points) == len(self._path):
            self._path = list(points)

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
        self.refresh()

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
