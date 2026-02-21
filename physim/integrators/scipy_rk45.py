from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
from scipy.integrate import solve_ivp

from physim.config import SimulationConfig
from physim.result import SimulationResult

EventFn = Callable[[float, np.ndarray], float]

@dataclass(frozen=True)
class SciPyRK45Integrator:
    """Интегратор на базе solve_ivp (RK45) с поддержкой событий."""
    name: str = "SciPy.solve_ivp(RK45)"

    def integrate(
            self,
            rhs,
            y0,
            config,
            model_name,
            params,
            event=None,
            event_terminal=True,
            event_direction=-1.0,
    ) -> SimulationResult:
        t_eval = config.t_eval()

        events = None
        if event is not None:
            def _ev(t: float, y: np.ndarray) -> float:
                return float(event(t, y))

            _ev.terminal = bool(event_terminal)  # type: ignore[attr-defined]
            _ev.direction = float(event_direction)  # type: ignore[attr-defined]
            events = _ev

        kwargs = dict(
            fun=rhs,
            t_span=(config.t0, config.t1),
            y0=y0,
            method="RK45",
            t_eval=t_eval,
            rtol=config.rtol,
            atol=config.atol,
            events=events,
        )

        if config.max_step is not None:
            kwargs["max_step"] = float(config.max_step)

        sol = solve_ivp(**kwargs)

        stop_reason = None
        if sol.status == 1:
            stop_reason = "event_triggered"
        elif sol.status == -1:
            stop_reason = "integration_failed"

        return SimulationResult(
            t=sol.t,
            y=sol.y,
            model_name=model_name,
            params=params,
            metrics={},
            stop_reason=stop_reason
        )
