from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Callable
import numpy as np

from physim.config import SimulationConfig
from physim.result import SimulationResult
from physim.integrators.base import Integrator
from physim.models.base import PhysicalModel

EventFn = Callable[[float, np.ndarray], float]

@dataclass
class Simulator:
    integrator: Integrator

    def run(self, model: PhysicalModel, config: SimulationConfig) -> SimulationResult:
        y0 = model.initial_state()
        event = model.stop_event() if config.event is None else config.event

        result = self.integrator.integrate(
            rhs=model.rhs,
            y0=y0,
            config=config,
            model_name=model.name,
            params=model.params_dict(),
            event=event,
            event_terminal=config.event_terminal,
            event_direction=config.event_direction
        )

        # Метрики (аккуратно и универсально)
        result.metrics.update(self._compute_metrics(model, result))
        return result

    def _compute_metrics(self, model: PhysicalModel, result: SimulationResult) -> dict[str, float]:
        metrics: dict[str, float] = {}

        # Для баллистики (если вектор состояния похож: [x, y, vx, vy])
        if result.n == 4:
            x = result.y[0, :]
            y = result.y[1, :]
            metrics["range_x"] = float(x[-1])
            metrics["max_height"] = float(np.max(y))
            metrics["flight_time"] = float(result.t[-1])

        # Для осциллятора (если [x, v])
        if result.n == 2:
            x = result.y[0, :]
            metrics["max_abs_x"] = float(np.max(np.abs(x)))
            metrics["final_abs_x"] = float(abs(x[-1]))

        return metrics
