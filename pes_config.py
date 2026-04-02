"""PES / IRC 任务统一配置文件（中文注释模板版）

使用说明
========
1. 一般只需要修改本文件，不需要改 `pes_core/` 里的核心代码。
2. 修改完成后，去 `run_pes.py` 里选择要执行的函数：
   - run_scan_1d()             扫描并绘制 1D PES
   - run_scan_2d()             扫描并绘制 2D PES
   - run_plot_2d_comparison()  读取多个 npz 绘制 2D PES 对比图
   - run_plot_3d_pes()         读取 2D PES 数据绘制 3D 势能面
   - run_export_csv()          把 PES 数据导出为 CSV
   - run_plot_irc()            读取 traj 绘制 IRC 势能轨迹
3. 新增的 3D PES 绘图功能读取 `plot_3d.npz_paths` 中的第一个可用 2D 数据文件。
   可通过 `plot_3d` 配置控制：
   - `elev` / `azim`：三维视角
   - `cmap`：配色
   - `add_contour_projection`：是否把等高线投影到底面
   - `contour_levels`：投影等高线层数
   z 轴和颜色条单位统一为 kcal/mol。
4. 本文件给出两套配置：
   - CONFIG：当前主配置，默认给你原项目配置
   - WATER_EXAMPLE_CONFIG：新的水分子扫描示例配置
5. 如果你想切换成水分子示例，只需把文件末尾改成：
   CONFIG = WATER_EXAMPLE_CONFIG

填写规则
========
一、坐标变量 CoordinateConfig
- key：程序内部用的名字，可自定义，如 `oh_bond_1`
- kind：`distance` 表示键长，`angle` 表示键角
- atom_indices：
  - 键长写两个原子编号，如 (0, 1)
  - 键角写三个原子编号，如 (1, 0, 2)
- display_name：显示名称，如 `O-H1`
- axis_label：坐标轴标签，如 `O-H bond length (Å)`
- unit：键长一般写 `angstrom`，键角一般写 `degree`
- values：扫描点列表，可用 `np.linspace(...)`
- grid_precision：扫描网格保留的小数位数；例如 3 表示所有扫描点会四舍五入到 0.001

二、计算器 CalculatorConfig
- `xtb`：GFN2-xTB
- `mace`：MACE
- `dft`：Gaussian
- `emt`：一个很轻量的 ASE 示例计算器，适合教学/测试小体系

三、路径
- 建议都写绝对路径或基于当前项目目录的路径
- 输出目录若不存在，程序会自动创建
"""

from __future__ import annotations

import copy
import numpy as np

from pes_core.config import (
    AppConfig,
    CalculatorConfig,
    Comparison2DConfig,
    CoordinateConfig,
    DEFAULT_CONFIG,
    ExportCSVConfig,
    IRCMethodConfig,
    IRCPlotConfig,
    Plot3DConfig,
    Scan1DConfig,
    Scan2DConfig,
)


# ============================================================
# 方案 1：当前项目主配置（默认启用）
# ============================================================
# 说明：
# - 这是在原有项目基础上保留的配置。
# - 你可以直接在这里修改原子编号、路径、坐标名、扫描范围。
PROJECT_CONFIG = copy.deepcopy(DEFAULT_CONFIG)

# -------------------------
# 1D PES 扫描配置
# -------------------------
# 示例：扫描一个键长
# grid_precision=3 表示扫描点会保留到小数点后 3 位
PROJECT_CONFIG.scan_1d = Scan1DConfig(
    reaction_name='1307',
    structure_path=PROJECT_CONFIG.scan_1d.structure_path,
    calculator=CalculatorConfig(
        method='xtb',
        options={},
    ),
    coordinate=CoordinateConfig(
        key='scan_coordinate',
        kind='distance',
        atom_indices=(14, 24),
        display_name='C2-H',
        axis_label='C2-H bond length (Å)',
        unit='angstrom',
        values=np.linspace(0.8, 2.2, 20),
    ),
    output_npz=PROJECT_CONFIG.scan_1d.output_npz,
    output_figure=PROJECT_CONFIG.scan_1d.output_figure,
    grid_precision=3,
)

# -------------------------
# 2D PES 扫描配置
# -------------------------
# 示例：同时扫描一个键长和一个键角
# grid_precision=3 表示二维网格点会统一保留到小数点后 3 位
PROJECT_CONFIG.scan_2d = Scan2DConfig(
    reaction_name='test',
    structure_path=PROJECT_CONFIG.scan_2d.structure_path,
    calculator=CalculatorConfig(
        method='xtb',
        options={},
    ),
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
    output_npz=PROJECT_CONFIG.scan_2d.output_npz,
    output_figure=PROJECT_CONFIG.scan_2d.output_figure,
    grid_precision=3,
)

# -------------------------
# 读取多个 npz 画 2D PES 对比图
# -------------------------
PROJECT_CONFIG.plot_2d = Comparison2DConfig(
    npz_paths={
        'dft': PROJECT_CONFIG.plot_2d.npz_paths['dft'],
        'mace': PROJECT_CONFIG.plot_2d.npz_paths['mace'],
        'xtb': PROJECT_CONFIG.plot_2d.npz_paths['xtb'],
    },
    output_figure=PROJECT_CONFIG.plot_2d.output_figure,
)

# -------------------------
# 读取 2D npz 画 3D 势能面
# -------------------------
# elev / azim 用于控制视角。
# add_contour_projection=True 时，会在底面叠加等高线投影。
PROJECT_CONFIG.plot_3d = Plot3DConfig(
    npz_paths={
        'dft': PROJECT_CONFIG.plot_2d.npz_paths['dft'],
        'mace': PROJECT_CONFIG.plot_2d.npz_paths['mace'],
        'xtb': PROJECT_CONFIG.plot_2d.npz_paths['xtb'],
    },
    output_figure='./npz_dir/2D_PES_comparison_3d.png',
    elev=30.0,
    azim=-60.0,
    cmap='RdBu_r',
    add_contour_projection=True,
    contour_levels=20,
)

# -------------------------
# 导出 CSV
# -------------------------
PROJECT_CONFIG.export_csv = ExportCSVConfig(
    npz_paths={
        'dft': PROJECT_CONFIG.export_csv.npz_paths['dft'],
        'mace': PROJECT_CONFIG.export_csv.npz_paths['mace'],
        'xtb': PROJECT_CONFIG.export_csv.npz_paths['xtb'],
    },
    output_csv=PROJECT_CONFIG.export_csv.output_csv,
)

# -------------------------
# IRC 势能轨迹绘图
# -------------------------
# x_mode 可选：
# - 'frame'：横坐标为帧序号
# - 'reaction_coordinate'：横坐标为累计反应坐标
PROJECT_CONFIG.irc_plot = IRCPlotConfig(
    methods={
        'dft': IRCMethodConfig(
            traj_path=PROJECT_CONFIG.irc_plot.methods['dft'].traj_path,
            ts_index=33,
        ),
        'mace': IRCMethodConfig(
            traj_path=PROJECT_CONFIG.irc_plot.methods['mace'].traj_path,
            ts_index=42,
        ),
        'xtb': IRCMethodConfig(
            traj_path=PROJECT_CONFIG.irc_plot.methods['xtb'].traj_path,
            ts_index=22,
        ),
    },
    output_figure=PROJECT_CONFIG.irc_plot.output_figure,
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
)


# ============================================================
# 方案 2：水分子势能面扫描示例（新建示例）
# ============================================================
# 说明：
# - 这是一个可直接参考的水分子模板。
# - 原子顺序假定为：O(0), H1(1), H2(2)
# - 1D 示例：扫描 O-H1 键长
# - 2D 示例：扫描 O-H1 键长 + H-O-H 键角
# - 计算器默认用 EMT，仅适合教学示例/流程测试，不代表高精度量化结果
WATER_EXAMPLE_CONFIG = AppConfig(
    scan_1d=Scan1DConfig(
        reaction_name='H2O_1D_example',
        structure_path='./examples/water/water.xyz',
        calculator=CalculatorConfig(
            method='emt',
            options={},
        ),
        coordinate=CoordinateConfig(
            key='oh1_bond',
            kind='distance',
            atom_indices=(0, 1),
            display_name='O-H1',
            axis_label='O-H1 bond length (Å)',
            unit='angstrom',
            values=np.linspace(0.7, 1.5, 25),
        ),
        output_npz='./examples/water/outputs/water_1d_pes.npz',
        output_figure='./examples/water/outputs/water_1d_pes.png',
        grid_precision=3,
    ),
    scan_2d=Scan2DConfig(
        reaction_name='H2O_2D_example',
        structure_path='./examples/water/water.xyz',
        calculator=CalculatorConfig(
            method='emt',
            options={},
        ),
        x_coordinate=CoordinateConfig(
            key='oh1_bond',
            kind='distance',
            atom_indices=(0, 1),
            display_name='O-H1',
            axis_label='O-H1 bond length (Å)',
            unit='angstrom',
            values=np.linspace(0.75, 1.45, 20),
        ),
        y_coordinate=CoordinateConfig(
            key='hoh_angle',
            kind='angle',
            atom_indices=(1, 0, 2),
            display_name='H-O-H',
            axis_label='H-O-H bond angle (degrees)',
            unit='degree',
            values=np.linspace(80, 130, 20),
        ),
        output_npz='./examples/water/outputs/water_2d_pes.npz',
        output_figure='./examples/water/outputs/water_2d_pes.png',
        grid_precision=3,
    ),
    plot_2d=Comparison2DConfig(
        npz_paths={
            'water_emt': './examples/water/outputs/water_2d_pes.npz',
        },
        output_figure='./examples/water/outputs/water_2d_pes_comparison.png',
    ),
    plot_3d=Plot3DConfig(
        npz_paths={
            'water_emt': './examples/water/outputs/water_2d_pes.npz',
        },
        output_figure='./examples/water/outputs/water_2d_pes_3d.png',
        elev=35.0,
        azim=-50.0,
        cmap='RdBu_r',
        add_contour_projection=True,
        contour_levels=20,
    ),
    export_csv=ExportCSVConfig(
        npz_paths={
            'water_emt': './examples/water/outputs/water_2d_pes.npz',
        },
        output_csv='./examples/water/outputs/water_2d_pes.csv',
    ),
    irc_plot=IRCPlotConfig(
        methods={
            # 如果未来你有水分子的 IRC 轨迹文件，可在这里填写
            # 'water_emt': IRCMethodConfig(traj_path='./examples/water/water_irc.traj', ts_index=None),
        },
        output_figure='./examples/water/outputs/water_irc_energy.png',
        x_mode='frame',
        coordinates=[
            CoordinateConfig(
                key='oh1_probe',
                kind='distance',
                atom_indices=(0, 1),
                display_name='O-H1',
                axis_label='O-H1 bond length (Å)',
                unit='angstrom',
                values=[],
            ),
            CoordinateConfig(
                key='hoh_probe',
                kind='angle',
                atom_indices=(1, 0, 2),
                display_name='H-O-H',
                axis_label='H-O-H bond angle (degrees)',
                unit='degree',
                values=[],
            ),
        ],
    ),
)


# ============================================================
# 当前启用的配置
# ============================================================
# 默认使用原项目配置。
# 如果想切换到水分子示例，请改成：
# CONFIG = WATER_EXAMPLE_CONFIG
CONFIG = PROJECT_CONFIG
