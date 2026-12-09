import math


class S_Curve:
    def __init__(self, max_vel: float, max_accel: float, max_jerk: float):
        self.max_vel = max_vel
        self.max_accel = max_accel
        self.max_jerk = max_jerk

        self.vel = 0.0
        self.accel = 0.0

    def reset(self, vel: float = 0.0) -> None:
        self.vel = vel
        self.accel = 0.0

    def update(self, target_vel: float, dt: float) -> float:
        if dt <= 0.0:
            return self.vel

        target_vel = max(-self.max_vel, min(self.max_vel, target_vel))
        err = target_vel - self.vel

        direction = math.copysign(1.0, err)
        ramp_down_vel = self.accel * abs(self.accel) / (2.0 * self.max_jerk)

        if direction * (err - ramp_down_vel) > 0:
            wanted_accel = direction * self.max_accel
        else:
            wanted_accel = 0.0

        max_da = self.max_jerk * dt
        da = max(-max_da, min(max_da, wanted_accel - self.accel))
        self.accel += da
        self.accel = max(-self.max_accel, min(self.max_accel, self.accel))

        new_vel = self.vel + self.accel * dt

        if (new_vel - target_vel) * direction > 0:
            new_vel = target_vel
            self.accel = 0.0

        self.vel = new_vel
        return self.vel
