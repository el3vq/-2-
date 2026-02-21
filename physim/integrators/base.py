from __future__ import annotations
from typing import Protocol, Optional, Callable
import numpy as np

from physim.config import SimulationConfig
from physim.result import SimulationResult

EventFn = Callable[[float, np.ndarray], float]

class Integrator(Protocol):
    """Стратегия интегрирования (паттерн Strategy)."""

    name: str

    def integrate(
        self,
        rhs: Callable[[float, np.ndarray], np.ndarray],
        y0: np.ndarray,
        config: SimulationConfig,
        model_name: str,
        params: dict,
        event: Optional[EventFn] = None,
        event_terminal: bool = True,
        event_direction: float = -1.0,
    ) -> SimulationResult:
        ...
