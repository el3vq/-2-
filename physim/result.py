from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import numpy as np

@dataclass
class SimulationResult:
    t: np.ndarray                 # shape: (m,)
    y: np.ndarray                 # shape: (n, m)
    model_name: str
    params: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    stop_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.t.ndim != 1:
            raise ValueError("t must be 1D")
        if self.y.ndim != 2:
            raise ValueError("y must be 2D (n, m)")
        if self.y.shape[1] != self.t.shape[0]:
            raise ValueError("y shape must be (n, len(t))")

    @property
    def m(self) -> int:
        return int(self.t.shape[0])

    @property
    def n(self) -> int:
        return int(self.y.shape[0])
