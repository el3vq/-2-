from __future__ import annotations
from typing import Protocol, Dict, Any, Optional, Callable
import numpy as np

EventFn = Callable[[float, np.ndarray], float]

class PhysicalModel(Protocol):
    """Физическая модель: задаёт RHS, начальные условия и (опционально) событие остановки."""
    name: str

    def initial_state(self) -> np.ndarray:
        ...

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        ...

    def params_dict(self) -> Dict[str, Any]:
        ...

    def stop_event(self) -> Optional[EventFn]:
        ...
