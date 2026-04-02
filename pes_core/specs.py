from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase.units import eV, kcal, mol

EV_TO_KCAL_MOL = eV / (kcal / mol)


@dataclass(frozen=True)
class CoordinateSpec:
    key: str
    kind: str
    atom_indices: tuple[int, ...]
    display_name: str
    axis_label: str
    unit: str
    values: np.ndarray

    def __post_init__(self) -> None:
        if self.kind not in {"distance", "angle"}:
            raise ValueError(f"Unsupported coordinate kind: {self.kind}")
        expected = 2 if self.kind == "distance" else 3
        if len(self.atom_indices) != expected:
            raise ValueError(
                f"{self.kind} coordinate requires {expected} atom indices, got {self.atom_indices}"
            )
        object.__setattr__(self, "values", np.asarray(self.values, dtype=float))

    def measure(self, atoms: Any) -> float:
        if self.kind == "distance":
            i, j = self.atom_indices
            return float(atoms.get_distance(i, j))
        i, j, k = self.atom_indices
        return float(atoms.get_angle(i, j, k))

    def apply(self, atoms: Any, value: float) -> None:
        if self.kind == "distance":
            i, j = self.atom_indices
            atoms.set_distance(i, j, float(value), fix=0)
            return
        i, j, k = self.atom_indices
        atoms.set_angle(i, j, k, float(value))

    @property
    def storage_key(self) -> str:
        return f"coord_{self.key}"


@dataclass
class PESDataset:
    method: str
    coordinate_specs: list[CoordinateSpec]
    energy: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    energy_unit: str = "eV"

    def __post_init__(self) -> None:
        self.energy = np.asarray(self.energy, dtype=float)
        if len(self.coordinate_specs) not in {1, 2}:
            raise ValueError("PESDataset currently supports only 1D or 2D PES")

    @property
    def dimension(self) -> int:
        return len(self.coordinate_specs)

    @property
    def coordinate_values(self) -> list[np.ndarray]:
        return [spec.values for spec in self.coordinate_specs]

    def relative_energy(self, to_unit: str = "kcal/mol") -> np.ndarray:
        relative = self.energy - np.min(self.energy)
        if to_unit == "eV":
            return relative
        if to_unit == "kcal/mol":
            return relative * EV_TO_KCAL_MOL
        raise ValueError(f"Unsupported energy unit: {to_unit}")
