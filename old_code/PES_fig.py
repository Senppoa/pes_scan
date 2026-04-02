"""Convenience entry points for plotting PES and IRC data."""

from __future__ import annotations

from pathlib import Path

from pes_config import CONFIG
from pes_core import extract_irc_profile, load_pes_datasets, load_traj_frames, plot_1d_pes, plot_2d_pes_comparison, plot_irc_energy_profile, reorder_irc_frames


def plot_2d_from_default_npz(npz_dir: str | Path | None = None) -> None:
    config = CONFIG.plot_2d
    if npz_dir is None:
        npz_paths = {method: Path(path) for method, path in config.npz_paths.items()}
        output_path = Path(config.output_figure)
    else:
        npz_dir = Path(npz_dir)
        npz_paths = {
            'dft': npz_dir / 'pes_dft_energies.npz',
            'mace': npz_dir / 'pes_mace_energies.npz',
            'xtb': npz_dir / 'pes_xtb_energies.npz',
        }
        output_path = npz_dir / '2D_PES.png'
    datasets = load_pes_datasets(npz_paths)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_2d_pes_comparison(datasets, output_path=str(output_path))


def plot_1d_from_npz(npz_paths: dict[str, str | Path], output_path: str | Path | None = None) -> None:
    datasets = load_pes_datasets(npz_paths)
    plot_1d_pes(datasets.values(), output_path=str(output_path) if output_path else None)


def plot_irc_from_traj(
    traj_paths: dict[str, str | Path] | None = None,
    ts_indices: dict[str, int] | None = None,
    x_mode: str | None = None,
    coordinate_specs=None,
    output_path: str | Path | None = None,
) -> None:
    config = CONFIG.irc_plot
    if traj_paths is None:
        traj_paths = {method: item.traj_path for method, item in config.methods.items()}
    if ts_indices is None:
        ts_indices = {method: item.ts_index for method, item in config.methods.items()}
    if x_mode is None:
        x_mode = config.x_mode
    if coordinate_specs is None:
        coordinate_specs = config.build_coordinates()
    if output_path is None:
        output_path = config.output_figure

    profiles = []
    for method, traj_path in traj_paths.items():
        frames = load_traj_frames(traj_path)
        frames = reorder_irc_frames(frames, ts_indices.get(method))
        profiles.append(extract_irc_profile(frames, method=method, coordinate_specs=coordinate_specs))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_irc_energy_profile(profiles, x_mode=x_mode, output_path=str(output_path))


if __name__ == '__main__':
    plot_2d_from_default_npz()
