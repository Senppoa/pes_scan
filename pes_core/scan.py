from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from ase.io import read

from .io import save_pes_dataset
from .specs import CoordinateSpec, PESDataset

CalculatorFactory = Callable[[], object]


def _rounded_values(values: np.ndarray, precision: int | None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if precision is None:
        return values
    return np.round(values, decimals=precision)


def _validate_value(actual: float, expected: float, tolerance: float = 1e-2) -> None:
    if not np.isclose(actual, expected, atol=tolerance):
        raise ValueError(f"Coordinate value mismatch: expected {expected}, got {actual}")


def scan_1d_pes(
    structure_path: str | Path,
    calculator_factory: CalculatorFactory,
    coordinate_spec: CoordinateSpec,
    method: str,
    output_npz: str | Path | None = None,
    grid_precision: int | None = None,
) -> PESDataset:
    scan_values = _rounded_values(coordinate_spec.values, grid_precision)
    energies = np.zeros(len(scan_values), dtype=float)
    actual_values = []

    for index, target_value in enumerate(scan_values):
        atoms = read(structure_path)
        coordinate_spec.apply(atoms, float(target_value))
        actual_value = coordinate_spec.measure(atoms)
        _validate_value(actual_value, float(target_value))
        atoms.calc = calculator_factory()
        energies[index] = atoms.get_potential_energy()
        actual_values.append(actual_value)

    dataset = PESDataset(
        method=method,
        coordinate_specs=[
            CoordinateSpec(
                key=coordinate_spec.key,
                kind=coordinate_spec.kind,
                atom_indices=coordinate_spec.atom_indices,
                display_name=coordinate_spec.display_name,
                axis_label=coordinate_spec.axis_label,
                unit=coordinate_spec.unit,
                values=np.asarray(actual_values, dtype=float),
            )
        ],
        energy=energies,
        metadata={"source_structure": str(structure_path)},
    )
    if output_npz is not None:
        save_pes_dataset(dataset, output_npz)
    return dataset


def scan_2d_pes(
    structure_path: str | Path,
    calculator_factory: CalculatorFactory,
    x_spec: CoordinateSpec,
    y_spec: CoordinateSpec,
    method: str,
    output_npz: str | Path | None = None,
    grid_precision: int | None = None,
) -> PESDataset:
    x_values = _rounded_values(x_spec.values, grid_precision)
    y_values = _rounded_values(y_spec.values, grid_precision)
    energies = np.zeros((len(x_values), len(y_values)), dtype=float)

    for i, x_value in enumerate(x_values):
        for j, y_value in enumerate(y_values):
            atoms = read(structure_path)
            x_spec.apply(atoms, float(x_value))
            y_spec.apply(atoms, float(y_value))
            _validate_value(x_spec.measure(atoms), float(x_value))
            _validate_value(y_spec.measure(atoms), float(y_value))
            atoms.calc = calculator_factory()
            energies[i, j] = atoms.get_potential_energy()

    dataset = PESDataset(
        method=method,
        coordinate_specs=[
            CoordinateSpec(
                key=x_spec.key,
                kind=x_spec.kind,
                atom_indices=x_spec.atom_indices,
                display_name=x_spec.display_name,
                axis_label=x_spec.axis_label,
                unit=x_spec.unit,
                values=np.asarray(x_values, dtype=float),
            ),
            CoordinateSpec(
                key=y_spec.key,
                kind=y_spec.kind,
                atom_indices=y_spec.atom_indices,
                display_name=y_spec.display_name,
                axis_label=y_spec.axis_label,
                unit=y_spec.unit,
                values=np.asarray(y_values, dtype=float),
            ),
        ],
        energy=energies,
        metadata={"source_structure": str(structure_path)},
    )
    if output_npz is not None:
        save_pes_dataset(dataset, output_npz)
    return dataset
