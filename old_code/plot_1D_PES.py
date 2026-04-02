from __future__ import annotations

from pathlib import Path

from pes_config import CONFIG
from pes_core import plot_1d_pes, scan_1d_pes


def main() -> None:
    config = CONFIG.scan_1d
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
    )
    plot_1d_pes([dataset], output_path=str(output_figure))


if __name__ == '__main__':
    main()
