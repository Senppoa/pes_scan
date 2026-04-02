import numpy as np
import matplotlib.pyplot as plt
from ase.units import kcal, kJ, mol, eV
from ase.io import read, write
import numpy.ma as ma
from ase.io.trajectory import TrajectoryReader

ev_to_kcal_mol = eV / (kcal/mol)
ev_to_kJ_mol = eV / (kJ/mol)

def energies_normalization(energies):
    """
    This function normalizes the energies by subtracting the minimum energy and dividing by the range of energies.
    """
    # 提取出最小能量值，单位换算为kcal/mol之后绘制颜色条
    energies_kJ_mol = [e * ev_to_kJ_mol for e in energies]
    min_energy = np.min(energies_kJ_mol)
    energies_kJ_mol = [e - min_energy for e in energies_kJ_mol]
    return energies_kJ_mol

def generate_energy_surface(bond_length, angle_range, energy_data):
    X, Y = np.meshgrid(bond_length, angle_range)
    Z = energy_data
    return X, Y, Z

# # 绘制1D-PES图
# rxn_name = '1307'
# npz_dir = f'./work/pes/1D_PES/{rxn_name}/'  # 存放PES数据的目录
# # 加载PES数据
# dft_pes = np.load(npz_dir + 'pes_dft_energies.npz')
# mace_pes = np.load(npz_dir + 'pes_mace_energies.npz')
# xtb_pes = np.load(npz_dir + 'pes_xtb_energies.npz')
#
# # 将能量各自归一化
# dft_pes_energies = energies_normalization(dft_pes['energy'])
# mace_pes_energies = energies_normalization(mace_pes['energy'])
# xtb_pes_energies = energies_normalization(xtb_pes['energy'])
#
# # 绘制1D-PES图
# fontsize = 24
# plt.figure(figsize=(10, 8))
# plt.plot(dft_pes['c2h_bond_lengths'], dft_pes_energies, label='DFT', color='grey', linewidth=6, alpha=0.7)
# plt.plot(mace_pes['c2h_bond_lengths'], mace_pes_energies, label='MACE', color='blue', linestyle='--')
# plt.plot(xtb_pes['c2h_bond_lengths'], xtb_pes_energies, label='GFN2-xTB', color='orange', linestyle='--')
# plt.xlabel('C-H Bond Distance (Å)',fontsize=fontsize)
# plt.ylabel('Energy (kcal/mol)', fontsize=fontsize)
# # 增大刻度值字体
# plt.tick_params(axis='both', labelsize=fontsize)
# plt.legend(fontsize=fontsize)
# plt.savefig(npz_dir + '/1D_PES.png', dpi=600)
# plt.show()


# # 绘制2D-PES图
# # 字体设置
# fontsize = 24
# fontweight = 'bold'
#
# # 创建网格
# c2h_bond_lengths = np.linspace(0.8, 2.3, 20)  # 键长范围 (Å)
# c1c2h_angles = np.linspace(100, 120, 20)      # 键角范围 (度)
# X, Y = np.meshgrid(c2h_bond_lengths, c1c2h_angles)
#
# # 数据目录与反应名称
# rxn_name = 'PH3'
# npz_dir = f'./work/pes/2D_PES/{rxn_name}/'
#
# # 加载 PES 数据
# dft_pes = np.load(npz_dir + 'pes_dft_energies.npz')
# mace_pes = np.load(npz_dir + 'pes_mace_energies.npz')
# xtb_pes = np.load(npz_dir + 'pes_xtb_energies.npz')
#
# # 能量归一化函数（确保你已定义）
# dft_pes_energies = energies_normalization(dft_pes['energy'])
# mace_pes_energies = energies_normalization(mace_pes['energy'])
# xtb_pes_energies = energies_normalization(xtb_pes['energy'])
#
# # 生成势能面网格数据函数（确保你已定义）
# X1, Y1, Z1 = generate_energy_surface(c2h_bond_lengths, c1c2h_angles, dft_pes_energies)
# X2, Y2, Z2 = generate_energy_surface(c2h_bond_lengths, c1c2h_angles, mace_pes_energies)
# X3, Y3, Z3 = generate_energy_surface(c2h_bond_lengths, c1c2h_angles, xtb_pes_energies)
#
# # 只在角度大于104°区域显示等高线
# Z1_masked = ma.masked_where(Y1 <= 104, Z1)
# Z2_masked = ma.masked_where(Y2 <= 104, Z2)
# Z3_masked = ma.masked_where(Y3 <= 104, Z3)
#
# # 设置画布
# fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
#
# # 色阶/等高线设置
# num_levels = 20  # 降低密度
#
# # DFT 图
# c1 = axes[0].contourf(X1, Y1, Z1, levels=num_levels, cmap='RdBu_r')
# axes[0].contour(X1, Y1, Z1_masked, levels=num_levels, colors='gray', linewidths=0.85)
# axes[0].set_title('DFT', fontsize=fontsize, fontweight=fontweight)
# axes[0].set_xlabel('C2-H Bond Length (Å)', fontsize=fontsize, fontweight=fontweight)
# axes[0].set_ylabel('C1-C2-H Bond Angle (degrees)', fontsize=fontsize, fontweight=fontweight, labelpad=10)
#
# # MACE 图
# c2 = axes[1].contourf(X2, Y2, Z2, levels=num_levels, cmap='RdBu_r')
# axes[1].contour(X2, Y2, Z2_masked, levels=num_levels, colors='gray', linewidths=0.85)
# axes[1].set_title('AL_MACE w/ NMS', fontsize=fontsize, fontweight=fontweight)
# axes[1].set_xlabel('C2-H Bond Length (Å)', fontsize=fontsize, fontweight=fontweight)
#
# # xTB 图
# c3 = axes[2].contourf(X3, Y3, Z3, levels=num_levels, cmap='RdBu_r')
# axes[2].contour(X3, Y3, Z3_masked, levels=num_levels, colors='gray', linewidths=0.85)
# axes[2].set_title('GFN2-xTB', fontsize=fontsize, fontweight=fontweight)
# axes[2].set_xlabel('C2-H Bond Length (Å)', fontsize=fontsize, fontweight=fontweight)
#
# # 坐标轴刻度加粗
# for ax in axes:
#     ax.tick_params(axis='both', labelsize=fontsize, width=2)
#     for label in (ax.get_xticklabels() + ax.get_yticklabels()):
#         label.set_fontweight(fontweight)
#
# # 添加共享颜色条
# cbar = fig.colorbar(c1, ax=axes, orientation='vertical', fraction=0.02, pad=0.02)
# cbar.ax.tick_params(labelsize=fontsize, width=2)
# for label in cbar.ax.get_yticklabels():
#     label.set_fontweight(fontweight)
#
# # 调整图像布局
# plt.tight_layout()
# plt.subplots_adjust(right=0.85, top=0.85)
# plt.savefig(npz_dir + '2D_PES.png', dpi=600)
# plt.show()


# 绘制1D IRC PES图
# 设置反应名称（换反应之后要改flag和原子序号）
rxn_name = 'PH3'

# 加载IRC轨迹数据
mace_irc = TrajectoryReader(f'./work/pes/irc/al_mace/{rxn_name}/{rxn_name}_irc.traj')
dft_irc = TrajectoryReader(f'./work/pes/irc/dft/{rxn_name}/{rxn_name}_irc.traj')
xtb_irc = TrajectoryReader(f'./work/pes/irc/xtb/{rxn_name}/{rxn_name}_irc.traj')

# 设置 IRC 轨迹分割点
flag1, flag2, flag3 = 42, 33, 22
mace_irc_traj = [mace_irc[i] for i in range(flag1 - 1, -1, -1)] + list(mace_irc[flag1:])
dft_irc_traj = [dft_irc[i] for i in range(flag2 - 1, -1, -1)] + list(dft_irc[flag2:])
xtb_irc_traj = [xtb_irc[i] for i in range(flag3 - 1, -1, -1)] + list(xtb_irc[flag3:])

# 提取能量
mace_irc_energies = [atom.calc.results['energy'] for atom in mace_irc_traj]
dft_irc_energies = [atom.calc.results['energy'] for atom in dft_irc_traj]
xtb_irc_energies = [atom.calc.results['energy'] for atom in xtb_irc_traj]

# 能量归一化
dft_irc_energies = energies_normalization(dft_irc_energies)
mace_irc_energies = energies_normalization(mace_irc_energies)
xtb_irc_energies = energies_normalization(xtb_irc_energies)

# 提取距离与角度
mace_irc_C2H_distances = [atoms.get_distance(12, 1) for atoms in mace_irc_traj]
dft_irc_C2H_distances = [atoms.get_distance(12, 1) for atoms in dft_irc_traj]
xtb_irc_C2H_distances = [atoms.get_distance(12, 1) for atoms in xtb_irc_traj]

mace_irc_C1C2H_angles = [atoms.get_angle(15, 12, 1) for atoms in mace_irc_traj]
dft_irc_C1C2H_angles = [atoms.get_angle(15, 12, 1) for atoms in dft_irc_traj]
xtb_irc_C1C2H_angles = [atoms.get_angle(15, 12, 1) for atoms in xtb_irc_traj]

# 开始绘图
fontsize = 40
linewidth = 6

plt.figure(figsize=(20, 14))
plt.plot(dft_irc_C2H_distances, dft_irc_C1C2H_angles, label='DFT', color='grey', linewidth=12, alpha=0.7)
plt.plot(mace_irc_C2H_distances, mace_irc_C1C2H_angles, label='AL_MACE w/ NMS', color='blue', linewidth=linewidth, linestyle='--')
plt.plot(xtb_irc_C2H_distances, xtb_irc_C1C2H_angles, label='GFN2-xTB', color='green', linewidth=linewidth, linestyle='--')

# 设置坐标轴标签
plt.xlabel('C2-H bond length (Å)', fontsize=fontsize, fontweight='bold', labelpad=12)
plt.ylabel('C1-C2-H bond angle (degrees)', fontsize=fontsize, fontweight='bold', labelpad=12)

# 获取坐标轴对象并设置外观
ax = plt.gca()
for spine in ax.spines.values():
    spine.set_linewidth(4)

# 设置刻度线朝内，字号加粗
ax.tick_params(
    axis='both', which='major',
    direction='in', length=8, width=3,
    labelsize=fontsize
)
ax.tick_params(
    axis='both', which='minor',
    direction='in', length=4, width=2
)
# 加粗坐标轴刻度数字字体
for tick in ax.get_xticklabels() + ax.get_yticklabels():
    tick.set_fontweight('bold')

# 设置图例并加粗字体
legend = plt.legend(fontsize=fontsize, frameon=False, loc='lower right')
for text in legend.get_texts():
    text.set_fontweight('bold')

# 保存图像
plt.tight_layout()
plt.savefig(f'./work/pes/irc/{rxn_name}-1D_IRC_PES.png', dpi=600)
plt.show()