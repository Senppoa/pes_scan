from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from .irc import IRCProfile
from .specs import PESDataset

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False


def plot_1d_pes(
    datasets: Iterable[PESDataset],
    output_path: str | None = None,
    normalize: bool = True,
    figsize: tuple[float, float] = (10, 8),
    dpi: int = 600,
) -> None:
    datasets = list(datasets)
    if not datasets:
        raise ValueError('datasets cannot be empty')

    plt.figure(figsize=figsize)
    for dataset in datasets:
        spec = dataset.coordinate_specs[0]
        y_values = dataset.relative_energy() if normalize else dataset.energy
        plt.plot(spec.values, y_values, marker='o', label=dataset.method)

    plt.xlabel(datasets[0].coordinate_specs[0].axis_label)
    plt.ylabel('Energy (kcal/mol)' if normalize else f"Energy ({datasets[0].energy_unit})")
    plt.legend()
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=dpi)
    plt.show()


def _validate_same_grid(datasets: list[PESDataset]) -> None:
    base_x = datasets[0].coordinate_specs[0].values
    base_y = datasets[0].coordinate_specs[1].values
    for dataset in datasets[1:]:
        if not np.array_equal(base_x, dataset.coordinate_specs[0].values):
            raise ValueError('All 2D datasets must share the same x grid')
        if not np.array_equal(base_y, dataset.coordinate_specs[1].values):
            raise ValueError('All 2D datasets must share the same y grid')


def plot_2d_pes(
    dataset: PESDataset,
    output_path: str | None = None,
    normalize: bool = True,
    n_levels: int = 30,
    dpi: int = 600,
) -> None:
    if dataset.dimension != 2:
        raise ValueError('plot_2d_pes requires a 2D dataset')

    x_spec, y_spec = dataset.coordinate_specs
    x_grid, y_grid = np.meshgrid(x_spec.values, y_spec.values, indexing='ij')
    z_values = dataset.relative_energy() if normalize else dataset.energy

    plt.figure(figsize=(8, 6))
    contour = plt.contourf(x_grid, y_grid, z_values, levels=n_levels, cmap='RdBu_r')
    plt.contour(x_grid, y_grid, z_values, levels=n_levels, colors='gray', linewidths=0.5)
    plt.xlabel(x_spec.axis_label)
    plt.ylabel(y_spec.axis_label)
    plt.title(dataset.method.upper())
    colorbar = plt.colorbar(contour)
    colorbar.set_label('Energy (kcal/mol)' if normalize else f'Energy ({dataset.energy_unit})')
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_2d_pes_comparison(
    dataset_map: dict[str, PESDataset],
    output_path: str | None = None,
    normalize: bool = True,
    n_levels: int = 30,
    fontsize: int = 24,
    fontweight: str = 'bold',
    dpi: int = 600,
) -> None:
    datasets = list(dataset_map.values())
    if not datasets:
        raise ValueError('dataset_map cannot be empty')
    if any(dataset.dimension != 2 for dataset in datasets):
        raise ValueError('All datasets must be 2D for comparison plotting')

    _validate_same_grid(datasets)
    x_spec, y_spec = datasets[0].coordinate_specs
    x_grid, y_grid = np.meshgrid(x_spec.values, y_spec.values, indexing='ij')
    z_arrays = [dataset.relative_energy() if normalize else dataset.energy for dataset in datasets]
    levels = np.linspace(min(array.min() for array in z_arrays), max(array.max() for array in z_arrays), n_levels)

    fig, axes = plt.subplots(1, len(datasets), figsize=(8 * len(datasets), 6), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    contour = None
    for ax, (method, dataset), z_values in zip(axes, dataset_map.items(), z_arrays):
        contour = ax.contourf(x_grid, y_grid, z_values, levels=levels, cmap='RdBu_r')
        ax.contour(x_grid, y_grid, z_values, levels=levels, colors='gray', linewidths=0.5)
        ax.set_title(method.upper(), fontsize=fontsize, fontweight=fontweight)
        ax.set_xlabel(x_spec.axis_label, fontsize=fontsize, fontweight=fontweight)
        ax.tick_params(axis='both', labelsize=fontsize - 4, width=2)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight(fontweight)

    axes[0].set_ylabel(y_spec.axis_label, fontsize=fontsize, fontweight=fontweight)
    colorbar = fig.colorbar(contour, ax=axes, orientation='vertical', fraction=0.02, pad=0.02)
    colorbar.set_label('Energy (kcal/mol)' if normalize else f'Energy ({datasets[0].energy_unit})', fontsize=fontsize, fontweight=fontweight)
    colorbar.ax.tick_params(labelsize=fontsize - 4, width=2)

    plt.subplots_adjust(right=0.85, wspace=0.3)
    if output_path:
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_3d_pes(
    dataset: PESDataset,
    output_path: str | None = None,
    cmap: str = 'RdBu_r',
    dpi: int = 600,
    figsize: tuple[float, float] = (10, 8),
    elev: float = 30,
    azim: float = -60,
    add_contour_projection: bool = True,
    contour_levels: int = 20,
) -> None:
    if dataset.dimension != 2:
        raise ValueError('plot_3d_pes requires a 2D dataset')

    x_spec, y_spec = dataset.coordinate_specs
    x_grid, y_grid = np.meshgrid(x_spec.values, y_spec.values, indexing='ij')
    z_values = dataset.relative_energy()

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    vmin = float(np.min(z_values))
    vmax = float(np.max(z_values))
    z_offset = vmin - 0.12 * max(vmax - vmin, 1.0)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    facecolors = cm.get_cmap(cmap)(norm(z_values))

    ax.plot_surface(
        x_grid,
        y_grid,
        z_values,
        facecolors=facecolors,
        rstride=1,
        cstride=1,
        linewidth=0.25,
        edgecolor='none',
        antialiased=True,
        shade=False,
    )

    if add_contour_projection:
        ax.contour(
            x_grid,
            y_grid,
            z_values,
            zdir='z',
            offset=z_offset,
            levels=contour_levels,
            colors='gray',
            linewidths=0.8,
        )
        ax.set_zlim(z_offset, vmax)

    scalar_mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar_mappable.set_array(z_values)
    colorbar = fig.colorbar(scalar_mappable, ax=ax, shrink=0.7, pad=0.12)
    colorbar.set_label('Energy (kcal/mol)')

    ax.set_xlabel(x_spec.axis_label)
    ax.set_ylabel(y_spec.axis_label)
    ax.set_zlabel('Energy (kcal/mol)')
    ax.set_title(f'{dataset.method.upper()} 3D PES')
    ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.show()


def plot_irc_energy_profile(
    profiles: Iterable[IRCProfile],
    x_mode: str = 'frame',
    output_path: str | None = None,
    dpi: int = 600,
) -> None:
    profiles = list(profiles)
    if not profiles:
        raise ValueError('profiles cannot be empty')

    plt.figure(figsize=(10, 8))
    for profile in profiles:
        if x_mode == 'frame':
            x_values = profile.frame_index
            x_label = 'Frame index'
        elif x_mode == 'reaction_coordinate':
            x_values = profile.reaction_coordinate
            x_label = 'Reaction coordinate'
        else:
            raise ValueError(f'Unsupported x_mode: {x_mode}')
        plt.plot(x_values, profile.relative_energy(), label=profile.method)

    plt.xlabel(x_label)
    plt.ylabel('Energy (kcal/mol)')
    plt.legend()
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=dpi)
    plt.show()
