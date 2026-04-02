from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .specs import CoordinateSpec, EV_TO_KCAL_MOL, PESDataset

LEGACY_X_KEYS = ("bond_lengths", "OH_bond_lengths", "c2h_bond_lengths")
LEGACY_Y_KEYS = ("angles", "COCl_angles", "c1c2h_angles")


def save_pes_dataset(dataset: PESDataset, output_path: str | Path) -> None:
    payload: dict[str, object] = {
        "energy": dataset.energy,
        "method": dataset.method,
        "energy_unit": dataset.energy_unit,
        "coord_keys": np.array([spec.key for spec in dataset.coordinate_specs], dtype=object),
        "coord_labels": np.array([spec.axis_label for spec in dataset.coordinate_specs], dtype=object),
        "coord_display_names": np.array([spec.display_name for spec in dataset.coordinate_specs], dtype=object),
        "coord_kinds": np.array([spec.kind for spec in dataset.coordinate_specs], dtype=object),
        "coord_units": np.array([spec.unit for spec in dataset.coordinate_specs], dtype=object),
    }
    for index, spec in enumerate(dataset.coordinate_specs):
        payload[f"coord_values_{index}"] = np.asarray(spec.values, dtype=float)
        payload[f"coord_atom_indices_{index}"] = np.asarray(spec.atom_indices, dtype=int)
    for key, value in dataset.metadata.items():
        payload[f"meta_{key}"] = value
    np.savez(output_path, **payload)


def _build_spec(
    key: str,
    values: np.ndarray,
    kind: str,
    axis_label: str | None = None,
    display_name: str | None = None,
    atom_indices: tuple[int, ...] | None = None,
    unit: str | None = None,
) -> CoordinateSpec:
    if unit is None:
        unit = "angstrom" if kind == "distance" else "degree"
    if axis_label is None:
        axis_label = display_name or key
    if display_name is None:
        display_name = key
    if atom_indices is None:
        atom_indices = (0, 1) if kind == "distance" else (0, 1, 2)
    return CoordinateSpec(
        key=key,
        kind=kind,
        atom_indices=atom_indices,
        display_name=display_name,
        axis_label=axis_label,
        unit=unit,
        values=np.asarray(values, dtype=float),
    )


def _to_str_list(array: np.ndarray) -> list[str]:
    return [str(item) for item in np.asarray(array, dtype=object).tolist()]


def _load_normalized_dataset(data: np.lib.npyio.NpzFile, method_override: str | None = None) -> PESDataset:
    keys = _to_str_list(data["coord_keys"])
    labels = _to_str_list(data["coord_labels"])
    display_names = _to_str_list(data["coord_display_names"]) if "coord_display_names" in data else labels
    kinds = _to_str_list(data["coord_kinds"])
    units = _to_str_list(data["coord_units"])

    specs: list[CoordinateSpec] = []
    for index, key in enumerate(keys):
        atom_key = f"coord_atom_indices_{index}"
        atom_indices = tuple(int(v) for v in data[atom_key].tolist()) if atom_key in data else None
        specs.append(
            _build_spec(
                key=key,
                values=data[f"coord_values_{index}"],
                kind=kinds[index],
                axis_label=labels[index],
                display_name=display_names[index],
                atom_indices=atom_indices,
                unit=units[index],
            )
        )

    metadata = {
        key.removeprefix("meta_"): data[key].tolist() if hasattr(data[key], "tolist") else data[key]
        for key in data.files
        if key.startswith("meta_")
    }
    method = method_override or str(data["method"].tolist())
    energy_unit = str(data["energy_unit"].tolist()) if "energy_unit" in data else "eV"
    return PESDataset(method=method, coordinate_specs=specs, energy=data["energy"], metadata=metadata, energy_unit=energy_unit)


def _find_legacy_key(data: np.lib.npyio.NpzFile, candidates: Iterable[str]) -> str | None:
    for key in candidates:
        if key in data.files:
            return key
    return None


def _load_legacy_dataset(data: np.lib.npyio.NpzFile, method: str | None = None) -> PESDataset:
    x_key = _find_legacy_key(data, LEGACY_X_KEYS)
    y_key = _find_legacy_key(data, LEGACY_Y_KEYS)
    if x_key is None:
        raise KeyError("Could not find a legacy x-coordinate key in NPZ file")

    energy = np.asarray(data["energy"], dtype=float)
    x_values = np.asarray(data[x_key], dtype=float)
    specs = [_build_spec(key=x_key, values=np.unique(x_values) if energy.ndim == 2 else x_values, kind="distance")]

    if y_key is not None and energy.ndim == 2:
        y_values = np.asarray(data[y_key], dtype=float)
        specs.append(_build_spec(key=y_key, values=np.unique(y_values), kind="angle"))

    dataset_method = method or "unknown"
    return PESDataset(method=dataset_method, coordinate_specs=specs, energy=energy)


def load_pes_dataset(npz_path: str | Path, method: str | None = None) -> PESDataset:
    with np.load(npz_path, allow_pickle=True) as data:
        if "coord_keys" in data.files:
            return _load_normalized_dataset(data, method_override=method)
        return _load_legacy_dataset(data, method=method)


def load_pes_datasets(npz_paths: dict[str, str | Path]) -> dict[str, PESDataset]:
    return {method: load_pes_dataset(path, method=method) for method, path in npz_paths.items()}


def export_pes_csv(dataset_map: dict[str, PESDataset], output_csv: str | Path) -> pd.DataFrame:
    if not dataset_map:
        raise ValueError("dataset_map cannot be empty")

    first_dataset = next(iter(dataset_map.values()))
    coords = first_dataset.coordinate_specs
    if first_dataset.dimension == 1:
        frame = pd.DataFrame({coords[0].axis_label: coords[0].values})
    else:
        x_grid, y_grid = np.meshgrid(coords[0].values, coords[1].values, indexing="ij")
        frame = pd.DataFrame({
            coords[0].axis_label: x_grid.ravel(),
            coords[1].axis_label: y_grid.ravel(),
        })

    for method, dataset in dataset_map.items():
        raw = dataset.energy.ravel()
        kcal = raw * EV_TO_KCAL_MOL
        frame[f"{method}_energy (eV)"] = raw
        frame[f"{method}_energy (kcal/mol)"] = kcal
        frame[f"{method}_energy_normalized (kcal/mol)"] = (dataset.energy.ravel() - np.min(dataset.energy)) * EV_TO_KCAL_MOL

    frame.to_csv(output_csv, index=False, float_format="%.6f")
    return frame
