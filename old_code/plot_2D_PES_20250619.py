from xtb.ase.calculator import XTB
import os
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read, write
from ase.visualize import view
from ase.io.trajectory import TrajectoryReader
from mace.calculators import MACECalculator
from ase.calculators.gaussian import Gaussian
import matplotlib.ticker as ticker
from ase.units import kcal, mol, eV
from ase.constraints import FixAtoms, FixBondLengths, FixBondLength

ev_to_kcal_mol = eV / (kcal/mol)

# 设置扫描范围
c2h_bond_lengths = np.linspace(0.8, 2.2, 20)  # C-H 键长范围 (Å)
c1c2h_angles = np.linspace(100, 120, 20)  # C-Rh-H 键角范围 (度)

rxn_name = 'PH3'
method = 'mace'
# 初始化计算器 (此处使用 MACE 计算器，实际应根据需求调整)
if method == 'mace':
    calculator = MACECalculator(model_paths='./models/mace_model/al_nms/Wilkinson_nms_AL_stagetwo.model', device='cuda')
if method == 'xtb':
    calculator = XTB(method='GFN2-xTB')
if method == 'dft':
    calculator = Gaussian(
        label=f'gau_{rxn_name}',
        cpu='0-7',
        # nprocshared=28,
        # mem='64GB',
        charge=0,
        mult=1,
        nosave=None,
        method='wb97xd',
        basis='def2svp',
    )

# 输入输出路径
input_dir = f'./work/pes/inputs'
output_dir = f'./work/pes/2D_PES/{rxn_name}'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 存储能量的矩阵
energies = np.zeros((len(c2h_bond_lengths), len(c1c2h_angles)))
# energies = np.load('./work/pes/pes_dft_energies.npz')['my_array']
b = []  # 存储 C-H 键长
a = []  # 存储 C1-C2-H 键角

# 扫描 C-H 键长和 C-Rh-H 键角
for i, c2h_bond_length in enumerate(c2h_bond_lengths):
    for j, c1c2h_angle in enumerate(c1c2h_angles):
        # 创建分子
        molecule = read(os.path.join(input_dir, f'{rxn_name}.xyz'))

        # 设置 C2-H 键长
        molecule.set_distance(12, 1, c2h_bond_length, fix=0)
        # c = FixBondLengths([[1, 12], [12, 15]])
        c = FixBondLength(1, 12)
        molecule.set_constraint(c)

        # 设置 C1-C2-H 键角
        # indices = [1] + [i for i in range(12, 18)]
        # molecule.set_constraint(indices)
        molecule.set_angle(15, 12, 1, c1c2h_angle)

        c2h_bond_length_actual = molecule.get_distance(12, 1)
        assert np.isclose(c2h_bond_length, c2h_bond_length_actual,
                          atol=1e-2), f"设置的 C2-H 键长不正确: {c2h_bond_length_actual} Å"
        b.append(c2h_bond_length_actual)

        c1c2h_angle_actual = molecule.get_angle(15, 12, 1)
        assert np.isclose(c1c2h_angle, c1c2h_angle_actual,
                          atol=1e-2), f"设置的 C1-C2-H 键角不正确: {c2h_bond_length_actual}°"
        a.append(c1c2h_angle_actual)

        # # 保存对应结构的分子
        # xyz_dir = './work/pes/Rh_p.xyz'
        # write(xyz_dir, molecule)

        # 设置计算器
        molecule.calc = calculator

        # 计算势能
        energy = molecule.get_potential_energy()

        # 保存能量值
        energies[i, j] = energy
        print(f'C2-H: {c2h_bond_length_actual:.2f} Å, C1-C2-H: {c1c2h_angle_actual:.2f}°, Energy: {energy:.6f} eV')

# 将计算的网格数据保存为npz文件
np.savez(os.path.join(output_dir, f'pes_{method}_energies.npz'), energy=energies, c2h_bond_lengths=np.array(b), c1c2h_angles=np.array(a))

# 提取出最小能量值，单位换算为kcal/mol之后绘制颜色条
energies_kcal_mol = [e*ev_to_kcal_mol for e in energies]
min_energy = np.min(energies_kcal_mol)
energies_kcal_mol = [e-min_energy for e in energies_kcal_mol]

# 创建网格
X, Y = np.meshgrid(c2h_bond_lengths, c1c2h_angles)

# 绘制等高线图
plt.figure(figsize=(8, 6))
cp = plt.contourf(X, Y, energies_kcal_mol, levels=100, cmap='RdBu_r')
# 添加颜色条并设置格式
cbar = plt.colorbar(cp)
# cbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.4e'))  # 使用科学计数法


# # 读取最低能量反应路径的 traj 文件
# rxn_name = 'PH3_ts'
# input_dir = f'./work/pes/irc/al_mace/PH3_ts'
# output_dir = f'./work/pes/irc'
# if not os.path.exists(output_dir):
#     os.makedirs(output_dir)
# irc_traj = TrajectoryReader(os.path.join(input_dir, f'{rxn_name}_irc.traj'))
# flag = 42
# # 对irc正向逆向结果进行处理保存在irc_traject中
# arrange_irc = []
# for i in range(flag - 1, -1, -1):
#     arrange_irc.append(irc_traj[i])
# arrange_irc.extend(irc_traj[flag:])
#
# # 存储轨迹点的 C-H 键长、C-Rh-H 角度及能量
# traj_bond_lengths = []
# traj_angles = []
# traj_energies = []
#
# # 遍历轨迹中的每个结构
# for molecule in arrange_irc:
#
#     # 计算 C-H 键长和 C-Rh-H 键角 (假设原子索引 0, 1 是 C, H，2 是 Rh)
#     ch_bond_length = molecule.get_distance(12, 1)
#     crhh_angle = molecule.get_angle(15, 12, 1)
#
#     # 计算势能
#     energy = molecule.calc.results['energy']
#
#     # 保存 C-H 键长、C-Rh-H 键角和能量
#     traj_bond_lengths.append(ch_bond_length)
#     traj_angles.append(crhh_angle)
#     traj_energies.append(energy)
#
#     print(f'From traj -> C2-H: {ch_bond_length:.2f} Å, C1-C2-H: {crhh_angle:.2f}°, Energy: {energy:.6f} eV')
#
# # 在等高线图上绘制轨迹点 (绿色圆圈) 和轨迹线 (绿色线)
# plt.plot(traj_bond_lengths, traj_angles, 'go-', label='Reaction Path', linewidth=2)
#
# # 添加标签和图例
# plt.xlabel('C2-H Bond Length (Å)')
# plt.ylabel('C1-C2-H Bond Angle (degrees)')
# plt.title(f'Potential Energy Surface (PES) of Rxn_{rxn_name}')
# # plt.legend()
#
# # 显示图像
# plt.savefig(os.path.join(output_dir, f'PES_{rxn_name}_{method}.png'))
# plt.show()
