from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np

EventFn = Callable[[float, np.ndarray], float]

@dataclass(frozen=True)
class SimulationConfig:
    """Параметры численного эксперимента."""
    t0: float
    t1: float
    num_points: int = 500
    rtol: float = 1e-7
    atol: float = 1e-9
    max_step: Optional[float] = None

    # Событие остановки (например: y <= 0 для баллистики)
    event: Optional[EventFn] = None
    event_terminal: bool = True
    event_direction: float = -1.0  # -1: пересечение сверху вниз

    def t_eval(self) -> np.ndarray:
        if self.num_points < 2:
            raise ValueError("num_points must be >= 2")
        return np.linspace(self.t0, self.t1, self.num_points)
