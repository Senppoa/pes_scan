from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase.calculators.emt import EMT

from .specs import CoordinateSpec


@dataclass
class CalculatorConfig:
    method: str
    options: dict[str, Any] = field(default_factory=dict)

    def build_factory(self):
        method = self.method.lower()
        if method == 'mace':
            from mace.calculators import MACECalculator

            options = {
                'model_paths': './models/mace_model/final_Rh_all_nms-f_stagetwo.model',
                'device': 'cuda',
                **self.options,
            }
            return lambda: MACECalculator(**options)
        if method == 'xtb':
            from xtb.ase.calculator import XTB

            options = {'method': 'GFN2-xTB', **self.options}
            return lambda: XTB(**options)
        if method == 'dft':
            from ase.calculators.gaussian import Gaussian

            options = {
                'cpu': '0-7',
                'charge': 0,
                'mult': 1,
                'nosave': None,
                'method': 'wb97xd',
                'basis': 'def2svp',
                **self.options,
            }
            label = options.pop('label', 'gau_job')
            return lambda: Gaussian(label=label, **options)
        if method == 'emt':
            return lambda: EMT()
        raise ValueError(f'Unsupported method: {self.method}')


@dataclass
class CoordinateConfig:
    key: str
    kind: str
    atom_indices: tuple[int, ...]
    display_name: str
    axis_label: str
    unit: str
    values: list[float] | np.ndarray

    def build(self) -> CoordinateSpec:
        return CoordinateSpec(
            key=self.key,
            kind=self.kind,
            atom_indices=self.atom_indices,
            display_name=self.display_name,
            axis_label=self.axis_label,
            unit=self.unit,
            values=np.asarray(self.values, dtype=float),
        )


@dataclass
class Scan1DConfig:
    reaction_name: str
    structure_path: str
    calculator: CalculatorConfig
    coordinate: CoordinateConfig
    output_npz: str
    output_figure: str
    grid_precision: int | None = None


@dataclass
class Scan2DConfig:
    reaction_name: str
    structure_path: str
    calculator: CalculatorConfig
    x_coordinate: CoordinateConfig
    y_coordinate: CoordinateConfig
    output_npz: str
    output_figure: str
    grid_precision: int | None = None


@dataclass
class Comparison2DConfig:
    npz_paths: dict[str, str]
    output_figure: str


@dataclass
class Plot3DConfig:
    npz_paths: dict[str, str]
    output_figure: str
    elev: float = 30.0
    azim: float = -60.0
    cmap: str = 'RdBu_r'
    add_contour_projection: bool = True
    contour_levels: int = 20


@dataclass
class ExportCSVConfig:
    npz_paths: dict[str, str]
    output_csv: str


@dataclass
class IRCMethodConfig:
    traj_path: str
    ts_index: int | None = None


@dataclass
class IRCPlotConfig:
    methods: dict[str, IRCMethodConfig]
    output_figure: str
    x_mode: str = 'frame'
    coordinates: list[CoordinateConfig] = field(default_factory=list)

    def build_coordinates(self) -> list[CoordinateSpec]:
        return [item.build() for item in self.coordinates]


@dataclass
class AppConfig:
    scan_1d: Scan1DConfig
    scan_2d: Scan2DConfig
    plot_2d: Comparison2DConfig
    plot_3d: Plot3DConfig
    export_csv: ExportCSVConfig
    irc_plot: IRCPlotConfig


BASE_DIR = Path(__file__).resolve().parent.parent
NPZ_DIR = BASE_DIR / 'npz_dir'
WORK_DIR = BASE_DIR / 'work' / 'pes'

DEFAULT_CONFIG = AppConfig(
    scan_1d=Scan1DConfig(
        reaction_name='1307',
        structure_path=str(WORK_DIR / 'inputs' / '1307.xyz'),
        calculator=CalculatorConfig(method='xtb'),
        coordinate=CoordinateConfig(
            key='scan_coordinate',
            kind='distance',
            atom_indices=(14, 24),
            display_name='C2-H',
            axis_label='C2-H bond length (Å)',
            unit='angstrom',
            values=np.linspace(0.8, 2.2, 20),
        ),
        output_npz=str(WORK_DIR / '1D_PES' / '1307' / 'pes_xtb_energies.npz'),
        output_figure=str(WORK_DIR / '1D_PES' / '1307' / 'PES_1307_xtb.png'),
    ),
    scan_2d=Scan2DConfig(
        reaction_name='test',
        structure_path=str(WORK_DIR / 'inputs' / 'test.xyz'),
        calculator=CalculatorConfig(method='xtb'),
        x_coordinate=CoordinateConfig(
            key='bond_coordinate',
            kind='distance',
            atom_indices=(0, 1),
            display_name='Bond',
            axis_label='Bond length (Å)',
            unit='angstrom',
            values=np.linspace(1.0, 2.5, 20),
        ),
        y_coordinate=CoordinateConfig(
            key='angle_coordinate',
            kind='angle',
            atom_indices=(0, 1, 2),
            display_name='Angle',
            axis_label='Bond angle (degrees)',
            unit='degree',
            values=np.linspace(70, 90, 20),
        ),
        output_npz=str(NPZ_DIR / 'pes_xtb_2d_energies.npz'),
        output_figure=str(NPZ_DIR / '2D_PES_xtb.png'),
    ),
    plot_2d=Comparison2DConfig(
        npz_paths={
            'dft': str(NPZ_DIR / 'pes_dft_energies.npz'),
            'mace': str(NPZ_DIR / 'pes_mace_energies.npz'),
            'xtb': str(NPZ_DIR / 'pes_xtb_energies.npz'),
        },
        output_figure=str(NPZ_DIR / '2D_PES_comparison.png'),
    ),
    plot_3d=Plot3DConfig(
        npz_paths={
            'dft': str(NPZ_DIR / 'pes_dft_energies.npz'),
            'mace': str(NPZ_DIR / 'pes_mace_energies.npz'),
            'xtb': str(NPZ_DIR / 'pes_xtb_energies.npz'),
        },
        output_figure=str(NPZ_DIR / '2D_PES_comparison_3d.png'),
        elev=30.0,
        azim=-60.0,
        cmap='RdBu_r',
        add_contour_projection=True,
        contour_levels=20,
    ),
    export_csv=ExportCSVConfig(
        npz_paths={
            'dft': str(NPZ_DIR / 'pes_dft_energies.npz'),
            'mace': str(NPZ_DIR / 'pes_mace_energies.npz'),
            'xtb': str(NPZ_DIR / 'pes_xtb_energies.npz'),
        },
        output_csv=str(NPZ_DIR / 'PES_data.csv'),
    ),
    irc_plot=IRCPlotConfig(
        methods={
            'dft': IRCMethodConfig(traj_path=str(WORK_DIR / 'irc' / 'dft' / 'PH3' / 'PH3_irc.traj'), ts_index=33),
            'mace': IRCMethodConfig(traj_path=str(WORK_DIR / 'irc' / 'al_mace' / 'PH3' / 'PH3_irc.traj'), ts_index=42),
            'xtb': IRCMethodConfig(traj_path=str(WORK_DIR / 'irc' / 'xtb' / 'PH3' / 'PH3_irc.traj'), ts_index=22),
        },
        output_figure=str(WORK_DIR / 'irc' / 'PH3_irc_energy.png'),
        x_mode='frame',
        coordinates=[
            CoordinateConfig(
                key='distance_probe',
                kind='distance',
                atom_indices=(12, 1),
                display_name='C2-H',
                axis_label='C2-H bond length (Å)',
                unit='angstrom',
                values=[],
            ),
            CoordinateConfig(
                key='angle_probe',
                kind='angle',
                atom_indices=(15, 12, 1),
                display_name='C1-C2-H',
                axis_label='C1-C2-H bond angle (degrees)',
                unit='degree',
                values=[],
            ),
        ],
    ),
)
