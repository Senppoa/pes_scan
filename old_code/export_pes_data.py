from __future__ import annotations

from pathlib import Path

from pes_config import CONFIG
from pes_core import export_pes_csv, load_pes_datasets


def main() -> None:
    config = CONFIG.export_csv
    npz_paths = {method: Path(path) for method, path in config.npz_paths.items()}
    existing_paths = {method: path for method, path in npz_paths.items() if path.exists()}
    if not existing_paths:
        raise FileNotFoundError('No configured NPZ files were found')

    output_csv = Path(config.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    datasets = load_pes_datasets(existing_paths)
    frame = export_pes_csv(datasets, output_csv)
    print(f'Data exported to: {output_csv}')
    print(f'Total rows: {len(frame)}')
    print(frame.head().to_string())


if __name__ == '__main__':
    main()
