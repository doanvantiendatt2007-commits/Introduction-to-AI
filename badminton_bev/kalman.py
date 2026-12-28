from typing import Optional, Tuple
import numpy as np


class PlayerKalmanTracker2D:
    def __init__(
        self,
        dt: float = 0.10,
        max_speed_mps: float = 15.0,
        max_coast_steps: int = 5,
        process_noise: float = 1.5,
        meas_noise: float = 0.25,
    ) -> None:
        self.dt = dt
        self.max_jump_m = max_speed_mps * dt
        self.max_coast_steps = max_coast_steps

        self.F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.85, 0.0],
                [0.0, 0.0, 0.0, 0.85],
            ],
            dtype=np.float64,
        )
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.Q = np.eye(4, dtype=np.float64) * process_noise * dt
        self.R = np.eye(2, dtype=np.float64) * meas_noise

        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.coast_steps = 0

    def reset(self) -> None:
        self.x = None
        self.P = None
        self.coast_steps = 0

    def update(
        self, meas_m: Optional[Tuple[float, float]]
    ) -> Tuple[Optional[Tuple[float, float]], float]:
        if self.x is None:
            if meas_m is None:
                return None, 0.0
            self.x = np.array([meas_m[0], meas_m[1], 0.0, 0.0], dtype=np.float64)
            self.P = np.eye(4, dtype=np.float64) * 0.5
            self.coast_steps = 0
            return (float(self.x[0]), float(self.x[1])), 0.0

        assert self.P is not None
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        use_meas = False
        if meas_m is not None:
            z = np.array([meas_m[0], meas_m[1]], dtype=np.float64)
            jump_dist = float(np.hypot(z[0] - x_pred[0], z[1] - x_pred[1]))
            if jump_dist <= self.max_jump_m * max(1, self.coast_steps + 1):
                use_meas = True

        if use_meas and meas_m is not None:
            z = np.array([meas_m[0], meas_m[1]], dtype=np.float64)
            y = z - (self.H @ x_pred)
            S = self.H @ P_pred @ self.H.T + self.R
            K = P_pred @ self.H.T @ np.linalg.inv(S)
            self.x = x_pred + K @ y
            self.P = (np.eye(4) - K @ self.H) @ P_pred
            self.coast_steps = 0
        else:
            self.coast_steps += 1
            if self.coast_steps > self.max_coast_steps:
                self.reset()
                return None, 0.0
            self.x = x_pred
            self.P = P_pred

        speed = float(np.hypot(self.x[2], self.x[3]))
        return (float(self.x[0]), float(self.x[1])), speed
