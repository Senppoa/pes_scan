"""Plot 2D PES from NPZ files using the shared PES utilities."""

from __future__ import annotations

from pathlib import Path

from pes_config import CONFIG
from pes_core import load_pes_datasets, plot_2d_pes_comparison


def main() -> None:
    config = CONFIG.plot_2d
    npz_paths = {method: Path(path) for method, path in config.npz_paths.items()}
    existing_paths = {method: path for method, path in npz_paths.items() if path.exists()}
    if not existing_paths:
        raise FileNotFoundError('No configured NPZ files were found')

    output_path = Path(config.output_figure)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    datasets = load_pes_datasets(existing_paths)
    plot_2d_pes_comparison(datasets, output_path=str(output_path))


if __name__ == '__main__':
    main()
