from __future__ import annotations
from dataclasses import dataclass
import numpy as np

Array = np.ndarray

@dataclass(frozen=True)
class State:
    """Вектор состояния системы (унифицированная оболочка)."""
    y: Array  # shape: (n,)

    def __post_init__(self) -> None:
        if not isinstance(self.y, np.ndarray):
            raise TypeError("State.y must be a numpy.ndarray")
        if self.y.ndim != 1:
            raise ValueError("State.y must be a 1D array")

    @property
    def n(self) -> int:
        return int(self.y.shape[0])
