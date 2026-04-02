from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase.io.trajectory import TrajectoryReader

from .specs import CoordinateSpec, EV_TO_KCAL_MOL


@dataclass
class IRCProfile:
    method: str
    frame_index: np.ndarray
    energy: np.ndarray
    reaction_coordinate: np.ndarray
    coordinate_traces: dict[str, np.ndarray] = field(default_factory=dict)

    def relative_energy(self) -> np.ndarray:
        return (self.energy - np.min(self.energy)) * EV_TO_KCAL_MOL


def load_traj_frames(traj_path: str | Path):
    trajectory = TrajectoryReader(traj_path)
    return [trajectory[i] for i in range(len(trajectory))]


def reorder_irc_frames(frames: list, ts_index: int | None = None) -> list:
    if ts_index is None:
        return list(frames)
    return [frames[i] for i in range(ts_index - 1, -1, -1)] + list(frames[ts_index:])


def _extract_energy(frame) -> float:
    if getattr(frame, "calc", None) is None or "energy" not in frame.calc.results:
        raise ValueError("Trajectory frame does not contain calculator energy results")
    return float(frame.calc.results["energy"])


def _reaction_coordinate(frames: list) -> np.ndarray:
    values = np.zeros(len(frames), dtype=float)
    for index in range(1, len(frames)):
        displacement = frames[index].positions - frames[index - 1].positions
        values[index] = values[index - 1] + float(np.linalg.norm(displacement))
    return values


def extract_irc_profile(
    frames: list,
    method: str,
    coordinate_specs: list[CoordinateSpec] | None = None,
) -> IRCProfile:
    energies = np.array([_extract_energy(frame) for frame in frames], dtype=float)
    traces: dict[str, np.ndarray] = {}
    for spec in coordinate_specs or []:
        traces[spec.key] = np.array([spec.measure(frame) for frame in frames], dtype=float)
    return IRCProfile(
        method=method,
        frame_index=np.arange(len(frames), dtype=int),
        energy=energies,
        reaction_coordinate=_reaction_coordinate(frames),
        coordinate_traces=traces,
    )
