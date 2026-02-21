from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional, Callable
import numpy as np

EventFn = Callable[[float, np.ndarray], float]

@dataclass(frozen=True)
class OscillatorParams:
    omega0: float = 2.0   # собственная частота
    gamma: float = 0.15   # коэффициент затухания
    x0: float = 1.0
    v0: float = 0.0

class DampedOscillatorModel:
    """
    Состояние y = [x, v]
    dx/dt = v
    dv/dt = -2*gamma*v - omega0^2 * x
    """
    name: str = "Damped harmonic oscillator"

    def __init__(self, p: OscillatorParams):
        self.p = p

    def initial_state(self) -> np.ndarray:
        return np.array([self.p.x0, self.p.v0], dtype=float)

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        x, v = y
        dx = v
        dv = -2.0 * self.p.gamma * v - (self.p.omega0 ** 2) * x
        return np.array([dx, dv], dtype=float)

    def stop_event(self) -> Optional[EventFn]:
        return None

    def params_dict(self) -> Dict[str, Any]:
        return {
            "omega0": self.p.omega0, "gamma": self.p.gamma,
            "x0": self.p.x0, "v0": self.p.v0
        }
