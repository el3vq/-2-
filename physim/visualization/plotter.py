from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt

from physim.result import SimulationResult

@dataclass
class Plotter:
    out_dir: Path

    def __post_init__(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def plot_ballistic_trajectory(self, result: SimulationResult, filename: str) -> Path:
        # y = [x, y, vx, vy]
        x = result.y[0, :]
        y = result.y[1, :]

        fig = plt.figure()
        plt.plot(x, y)
        plt.xlabel("x, м")
        plt.ylabel("y, м")
        plt.title("Траектория баллистического движения")
        plt.grid(True)

        path = self.out_dir / filename
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_oscillator(self, result: SimulationResult, filename: str) -> Path:
        # y = [x, v]
        t = result.t
        x = result.y[0, :]

        fig = plt.figure()
        plt.plot(t, x)
        plt.xlabel("t, c")
        plt.ylabel("x")
        plt.title("Затухающий гармонический осциллятор: x(t)")
        plt.grid(True)

        path = self.out_dir / filename
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return path
    def plot_ballistic_family(self, results: list[SimulationResult], filename: str) -> Path:
        fig = plt.figure()
        for r in results:
            x = r.y[0, :]
            y = r.y[1, :]
            k = r.params.get("k", "?")
            plt.plot(x, y, label=f"k = {k}")
        plt.xlabel("x, м")
        plt.ylabel("y, м")
        plt.title("Траектории баллистического движения при разных k")
        plt.grid(True)
        plt.legend()

        path = self.out_dir / filename
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_oscillator_family(self, results: list[SimulationResult], filename: str) -> Path:
        fig = plt.figure()
        for r in results:
            t = r.t
            x = r.y[0, :]
            gamma = r.params.get("gamma", "?")
            plt.plot(t, x, label=f"γ = {gamma}")
        plt.xlabel("t, c")
        plt.ylabel("x")
        plt.title("Затухающий гармонический осциллятор: x(t) при разных γ")
        plt.grid(True)
        plt.legend()

        path = self.out_dir / filename
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return path
