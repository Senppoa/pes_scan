"""Simple config-driven entry points for PES/IRC workflows.

使用方式：
- 先修改 `pes_config.py`
- 再执行本文件中对应函数，或直接在 `main()` 里切换任务
"""

from __future__ import annotations

from pathlib import Path

import pes_config
from pes_core import (
    export_pes_csv,
    extract_irc_profile,
    load_pes_datasets,
    load_traj_frames,
    plot_1d_pes,
    plot_2d_pes,
    plot_2d_pes_comparison,
    plot_3d_pes,
    plot_irc_energy_profile,
    reorder_irc_frames,
    scan_1d_pes,
    scan_2d_pes,
)


def run_scan_1d() -> None:
    config = pes_config.CONFIG.scan_1d
    output_npz = Path(config.output_npz)
    output_figure = Path(config.output_figure)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    output_figure.parent.mkdir(parents=True, exist_ok=True)

    dataset = scan_1d_pes(
        structure_path=config.structure_path,
        calculator_factory=config.calculator.build_factory(),
        coordinate_spec=config.coordinate.build(),
        method=config.calculator.method,
        output_npz=output_npz,
        grid_precision=config.grid_precision,
    )
    plot_1d_pes([dataset], output_path=str(output_figure))


def run_scan_2d() -> None:
    config = pes_config.CONFIG.scan_2d
    output_npz = Path(config.output_npz)
    output_figure = Path(config.output_figure)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    output_figure.parent.mkdir(parents=True, exist_ok=True)

    dataset = scan_2d_pes(
        structure_path=config.structure_path,
        calculator_factory=config.calculator.build_factory(),
        x_spec=config.x_coordinate.build(),
        y_spec=config.y_coordinate.build(),
        method=config.calculator.method,
        output_npz=output_npz,
        grid_precision=config.grid_precision,
    )
    plot_2d_pes(dataset, output_path=str(output_figure))


def run_plot_2d_comparison() -> None:
    config = pes_config.CONFIG.plot_2d
    npz_paths = {method: Path(path) for method, path in config.npz_paths.items()}
    existing_paths = {method: path for method, path in npz_paths.items() if path.exists()}
    if not existing_paths:
        raise FileNotFoundError('No configured NPZ files were found')

    output_path = Path(config.output_figure)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    datasets = load_pes_datasets(existing_paths)
    plot_2d_pes_comparison(datasets, output_path=str(output_path))


def run_plot_3d_pes() -> None:
    config = pes_config.CONFIG.plot_3d
    npz_paths = {method: Path(path) for method, path in config.npz_paths.items()}
    existing_paths = {method: path for method, path in npz_paths.items() if path.exists()}
    if not existing_paths:
        raise FileNotFoundError('No configured NPZ files were found')

    method, path = next(iter(existing_paths.items()))
    dataset = load_pes_datasets({method: path})[method]
    output_path = Path(config.output_figure)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_3d_pes(
        dataset,
        output_path=str(output_path),
        cmap=config.cmap,
        elev=config.elev,
        azim=config.azim,
        add_contour_projection=config.add_contour_projection,
        contour_levels=config.contour_levels,
    )


def run_export_csv() -> None:
    config = pes_config.CONFIG.export_csv
    npz_paths = {method: Path(path) for method, path in config.npz_paths.items()}
    existing_paths = {method: path for method, path in npz_paths.items() if path.exists()}
    if not existing_paths:
        raise FileNotFoundError('No configured NPZ files were found')

    output_csv = Path(config.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    datasets = load_pes_datasets(existing_paths)
    export_pes_csv(datasets, output_csv)


def run_plot_irc() -> None:
    config = pes_config.CONFIG.irc_plot
    output_path = Path(config.output_figure)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    profiles = []
    coordinate_specs = config.build_coordinates()
    for method, item in config.methods.items():
        frames = load_traj_frames(item.traj_path)
        frames = reorder_irc_frames(frames, item.ts_index)
        profiles.append(extract_irc_profile(frames, method=method, coordinate_specs=coordinate_specs))
    plot_irc_energy_profile(profiles, x_mode=config.x_mode, output_path=str(output_path))


def main() -> None:
    # 可选值：run_scan_1d / run_scan_2d / run_plot_2d_comparison / run_plot_3d_pes / run_export_csv / run_plot_irc
    # 如果你切换到了 WATER_EXAMPLE_CONFIG，推荐先试 run_scan_1d() 或 run_scan_2d()
    run_plot_2d_comparison()


if __name__ == '__main__':
    main()
