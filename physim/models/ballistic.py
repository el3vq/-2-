from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional, Callable
import numpy as np

EventFn = Callable[[float, np.ndarray], float]

@dataclass(frozen=True)
class BallisticParams:
    g: float = 9.81
    m: float = 1.0
    k: float = 0.1     # линейное сопротивление: F = -k v
    v0: float = 50.0
    angle_deg: float = 45.0
    x0: float = 0.0
    y0: float = 0.0

class BallisticModel:
    """
    Состояние y = [x, y, vx, vy]
    dx/dt = vx
    dy/dt = vy
    dvx/dt = -(k/m) vx
    dvy/dt = -g - (k/m) vy
    """
    name: str = "Ballistic motion with linear drag"

    def __init__(self, p: BallisticParams):
        self.p = p
        theta = np.deg2rad(p.angle_deg)
        self._vx0 = p.v0 * np.cos(theta)
        self._vy0 = p.v0 * np.sin(theta)

    def initial_state(self) -> np.ndarray:
        return np.array([self.p.x0, self.p.y0, self._vx0, self._vy0], dtype=float)

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        x, y_pos, vx, vy = y
        ax = -(self.p.k / self.p.m) * vx
        ay = -self.p.g - (self.p.k / self.p.m) * vy
        return np.array([vx, vy, ax, ay], dtype=float)

    def stop_event(self) -> Optional[EventFn]:
        # Остановка при приземлении: y = 0 (пересечение сверху вниз)
        def ground_event(t: float, y: np.ndarray) -> float:
            return float(y[1])  # y_pos
        return ground_event

    def params_dict(self) -> Dict[str, Any]:
        return {
            "g": self.p.g, "m": self.p.m, "k": self.p.k,
            "v0": self.p.v0, "angle_deg": self.p.angle_deg,
            "x0": self.p.x0, "y0": self.p.y0
        }
def ballistic_analytics(g: float, v0: float, angle_deg: float) -> dict[str, float]:
    """Аналитические характеристики для баллистики без сопротивления."""
    theta = np.deg2rad(angle_deg)
    R = (v0**2) * np.sin(2.0 * theta) / g
    H = (v0**2) * (np.sin(theta) ** 2) / (2.0 * g)
    T = 2.0 * v0 * np.sin(theta) / g
    return {"range_x": float(R), "max_height": float(H), "flight_time": float(T)}
