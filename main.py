from __future__ import annotations
from pathlib import Path

from physim.config import SimulationConfig
from physim.integrators import SciPyRK45Integrator
from physim.simulator import Simulator
from physim.models import BallisticModel, BallisticParams, DampedOscillatorModel, OscillatorParams
from physim.visualization import Plotter
from physim.models.ballistic import ballistic_analytics


def run_ballistic(plotter: Plotter) -> None:
    sim = Simulator(integrator=SciPyRK45Integrator())

    results = []
    for k in [0.0, 0.05, 0.1, 0.2]:
        model = BallisticModel(BallisticParams(k=k, v0=50.0, angle_deg=45.0))
        cfg = SimulationConfig(t0=0.0, t1=15.0, num_points=600)
        res = sim.run(model, cfg)
        results.append(res)

        print(f"[Ballistic k={k}] numeric metrics:", res.metrics)

        # Валидация: только для k=0 сравниваем с аналитикой
        if k == 0.0:
            a = ballistic_analytics(
                g=res.params["g"],
                v0=res.params["v0"],
                angle_deg=res.params["angle_deg"],
            )
            n = res.metrics

            def rel_err(num: float, ref: float) -> float:
                return float(abs(num - ref) / abs(ref)) if ref != 0 else float("nan")

            print("[Ballistic k=0] analytic metrics:", a)
            print("[Ballistic k=0] abs errors:", {
                "range_x": abs(n["range_x"] - a["range_x"]),
                "max_height": abs(n["max_height"] - a["max_height"]),
                "flight_time": abs(n["flight_time"] - a["flight_time"]),
            })
            print("[Ballistic k=0] rel errors (%):", {
                "range_x": 100.0 * rel_err(n["range_x"], a["range_x"]),
                "max_height": 100.0 * rel_err(n["max_height"], a["max_height"]),
                "flight_time": 100.0 * rel_err(n["flight_time"], a["flight_time"]),
            })

    plotter.plot_ballistic_family(results, "ballistic_compare.png")


    results = []
    for k in [0.0, 0.05, 0.1, 0.2]:
        model = BallisticModel(BallisticParams(k=k, v0=50.0, angle_deg=45.0))
        cfg = SimulationConfig(t0=0.0, t1=15.0, num_points=600)
        res = sim.run(model, cfg)
        results.append(res)
        print(f"[Ballistic k={k}] metrics:", res.metrics)

    plotter.plot_ballistic_family(results, "ballistic_compare.png")


def run_oscillator(plotter: Plotter) -> None:
    sim = Simulator(integrator=SciPyRK45Integrator())

    results = []
    for gamma in [0.05, 0.15, 0.35]:
        model = DampedOscillatorModel(OscillatorParams(omega0=2.0, gamma=gamma, x0=1.0, v0=0.0))
        cfg = SimulationConfig(t0=0.0, t1=20.0, num_points=800)
        res = sim.run(model, cfg)
        results.append(res)
        print(f"[Oscillator gamma={gamma}] metrics:", res.metrics)

    plotter.plot_oscillator_family(results, "oscillator_compare.png")


def main() -> None:
    # складываем картинки прямо туда, откуда LaTeX их сможет брать
    # можешь поменять на путь к твоей папке fig/ в вузовском проекте
    out = Path("fig")
    plotter = Plotter(out_dir=out)

    run_ballistic(plotter)
    run_oscillator(plotter)

    print(f"Графики сохранены в: {out.resolve()}")

if __name__ == "__main__":
    main()
