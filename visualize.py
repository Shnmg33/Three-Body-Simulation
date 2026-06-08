"""
可视化模块

包含:
  - plot_trajectories(): 绘制静态轨迹图
  - create_animation(): 生成 GIF 动画
  - plot_chaos_comparison(): 绘制混沌对比图
  - plot_energy(): 绘制能量随时间变化图
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互后端，用于服务器/脚本环境
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

from config import SimConfig

# ========== 全局样式配置 ==========

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

# 天体配色
BODY_COLORS = ["#E74C3C", "#3498DB", "#F39C12"]   # 红、蓝、金
BODY_LABELS = ["天体 1", "天体 2", "天体 3"]
TRAIL_COLORS = ["#F5B7B1", "#AED6F1", "#F9E79F"]  # 浅色拖尾
BG_COLOR = "#1C1C1C"  # 深色背景
GRID_COLOR = "#333333"


def setup_dark_style():
    """配置深色主题绘图样式"""
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": BG_COLOR,
        "axes.edgecolor": "#555555",
        "axes.labelcolor": "#CCCCCC",
        "axes.titlecolor": "#FFFFFF",
        "xtick.color": "#999999",
        "ytick.color": "#999999",
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.5,
        "legend.facecolor": "#2A2A2A",
        "legend.edgecolor": "#555555",
        "text.color": "#CCCCCC",
    })


def _draw_body_markers(ax, positions: np.ndarray, sizes: np.ndarray = None):
    """
    在 ax 上绘制三个天体的当前标记

    参数:
        ax: matplotlib axes
        positions: shape (3, 2) 当前位置
        sizes: shape (3,) 标记大小（与质量成正比）
    """
    if sizes is None:
        sizes = np.array([60, 60, 60])
    for i in range(3):
        ax.scatter(positions[i, 0], positions[i, 1],
                   c=BODY_COLORS[i], s=sizes[i], zorder=10,
                   edgecolors="white", linewidths=0.5,
                   label=BODY_LABELS[i])


def _draw_initial_markers(ax, positions: np.ndarray):
    """绘制初始位置标记（× 符号）"""
    for i in range(3):
        ax.scatter(positions[i, 0], positions[i, 1],
                   c="white", s=30, marker="X", zorder=5, alpha=0.6)


def plot_trajectories(
    t_array: np.ndarray,
    Y_array: np.ndarray,
    config: SimConfig,
    title: str = "三体问题",
    save_path: str = None,
    show_initial: bool = True,
    show_final: bool = True,
):
    """
    绘制静态轨迹图

    参数:
        t_array: shape (N,) 时间数组
        Y_array: shape (N, 12) 状态数组
        config: 模拟配置
        title: 图标题
        save_path: 保存路径，None 则不保存
        show_initial: 是否标记初始位置
        show_final: 是否标记终点位置
    """
    setup_dark_style()
    fig, ax = plt.subplots(figsize=(8, 8))

    N = Y_array.shape[0]
    state = Y_array.reshape(N, 3, 4)
    trajectories = state[:, :, :2]  # shape (N, 3, 2)

    # 绘制轨迹线
    for i in range(3):
        ax.plot(trajectories[:, i, 0], trajectories[:, i, 1],
                color=BODY_COLORS[i], linewidth=0.8, alpha=0.75,
                label=BODY_LABELS[i])

    # 标记初始位置
    if show_initial:
        init_pos = config.initial_positions
        for i in range(3):
            ax.scatter(init_pos[i, 0], init_pos[i, 1],
                       color=BODY_COLORS[i], s=100, marker="o",
                       edgecolors="white", linewidths=1.5, zorder=15)

    # 标记终点位置
    if show_final:
        final_pos = trajectories[-1]
        for i in range(3):
            ax.scatter(final_pos[i, 0], final_pos[i, 1],
                       color=TRAIL_COLORS[i], s=80, marker="s",
                       edgecolors="white", linewidths=0.8, zorder=15)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"{title} — {config.name}", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # 自动缩放留白
    ax.margins(0.1)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, facecolor=BG_COLOR, edgecolor="none")
        print(f"[info] 轨迹图已保存至: {save_path}")

    plt.close(fig)


def create_animation(
    t_array: np.ndarray,
    Y_array: np.ndarray,
    config: SimConfig,
    save_path: str = "output/three_body.gif",
    fps: int = 30,
    trail_length: int = 80,
    step_skip: int = 2,
    show_energy: bool = True,
):
    """
    生成 GIF 动画

    参数:
        t_array: shape (N,) 时间数组
        Y_array: shape (N, 12) 状态数组
        config: 模拟配置
        save_path: 保存路径
        fps: 每秒帧数
        trail_length: 拖尾帧数
        step_skip: 帧跳过步数（加速动画渲染）
        show_energy: 是否显示能量子图
    """
    setup_dark_style()

    N = Y_array.shape[0]
    state = Y_array.reshape(N, 3, 4)
    trajectories = state[:, :, :2]  # shape (N, 3, 2)

    # 计算能量
    from three_body import ThreeBodySystem
    system = ThreeBodySystem(config.masses, config.G, config.softening)
    energies = np.array([system.compute_energy(Y_array[j]) for j in range(N)])
    energy_total = energies["total"] if energies.dtype.names else np.array([e["total"] for e in energies])

    if isinstance(energies, np.ndarray) and energies.dtype.names is None:
        # energies is a structured dict-like array from list of dicts
        pass

    # 重新计算 energies 为普通数组
    energy_kinetic = np.array([system.compute_energy(Y_array[j])["kinetic"] for j in range(N)])
    energy_potential = np.array([system.compute_energy(Y_array[j])["potential"] for j in range(N)])
    energy_total = np.array([system.compute_energy(Y_array[j])["total"] for j in range(N)])

    if show_energy:
        fig, (ax_main, ax_energy) = plt.subplots(
            1, 2, figsize=(14, 6),
            gridspec_kw={"width_ratios": [1, 0.6]}
        )
    else:
        fig, ax_main = plt.subplots(figsize=(8, 8))
        ax_energy = None

    fig.patch.set_facecolor(BG_COLOR)

    # 计算坐标轴范围
    margin = 0.15
    x_min = np.min(trajectories[:, :, 0]) - margin
    x_max = np.max(trajectories[:, :, 0]) + margin
    y_min = np.min(trajectories[:, :, 1]) - margin
    y_max = np.max(trajectories[:, :, 1]) + margin

    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(y_min, y_max)
    ax_main.set_aspect("equal")
    ax_main.grid(True, alpha=0.3)
    ax_main.set_xlabel("X")
    ax_main.set_ylabel("Y")

    # 轨迹线（累积绘制）
    trail_lines = []
    for i in range(3):
        line, = ax_main.plot([], [], color=BODY_COLORS[i], linewidth=0.6, alpha=0.5)
        trail_lines.append(line)

    # 当前位置散点
    body_scatters = []
    for i in range(3):
        sc = ax_main.scatter([], [], color=BODY_COLORS[i], s=80,
                             edgecolors="white", linewidths=1.0, zorder=20)
        body_scatters.append(sc)

    # 时间文本
    time_text = ax_main.text(0.02, 0.98, "", transform=ax_main.transAxes,
                             fontsize=10, color="white", va="top",
                             family="monospace")

    # 标题
    ax_main.set_title(config.name, fontsize=12, fontweight="bold")

    # 能量子图
    if show_energy and ax_energy is not None:
        ax_energy.set_xlabel("时间")
        ax_energy.set_ylabel("能量")
        ax_energy.set_title("系统能量", fontsize=11)
        ax_energy.grid(True, alpha=0.3)

        e_kin_line, = ax_energy.plot([], [], color="#E74C3C", linewidth=1.0, label="动能 T")
        e_pot_line, = ax_energy.plot([], [], color="#3498DB", linewidth=1.0, label="势能 U")
        e_tot_line, = ax_energy.plot([], [], color="#2ECC71", linewidth=1.5, label="总能量 E")

        e_all = np.concatenate([energy_kinetic, energy_potential, energy_total])
        e_margin = (np.max(e_all) - np.min(e_all)) * 0.2
        ax_energy.set_xlim(0, config.t_max)
        ax_energy.set_ylim(np.min(e_all) - e_margin, np.max(e_all) + e_margin)
        ax_energy.legend(loc="upper right", fontsize=8)
        ax_energy.yaxis.tick_right()
        ax_energy.yaxis.set_label_position("right")

    # 帧索引列表（跳帧）
    frame_indices = list(range(0, N, step_skip))
    if frame_indices[-1] != N - 1:
        frame_indices.append(N - 1)

    total_frames = len(frame_indices)
    print(f"[info] 动画总帧数: {total_frames} (每 {step_skip} 帧采样)")

    def animate(idx):
        """动画更新函数"""
        frame = frame_indices[idx]

        # 更新轨迹拖尾
        trail_start = max(0, frame - trail_length)
        for i in range(3):
            trail_lines[i].set_data(
                trajectories[trail_start:frame + 1, i, 0],
                trajectories[trail_start:frame + 1, i, 1],
            )

        # 更新天体位置
        current_pos = trajectories[frame]
        for i in range(3):
            body_scatters[i].set_offsets([current_pos[i, 0], current_pos[i, 1]])

        # 更新时间
        time_text.set_text(f"t = {t_array[frame]:.2f}")

        # 更新能量子图
        if show_energy and ax_energy is not None:
            e_kin_line.set_data(t_array[:frame + 1], energy_kinetic[:frame + 1])
            e_pot_line.set_data(t_array[:frame + 1], energy_potential[:frame + 1])
            e_tot_line.set_data(t_array[:frame + 1], energy_total[:frame + 1])

        artists = [*trail_lines, *body_scatters, time_text]
        if show_energy and ax_energy is not None:
            artists.extend([e_kin_line, e_pot_line, e_tot_line])
        return artists

    ani = animation.FuncAnimation(
        fig, animate, frames=total_frames,
        interval=1000 / fps, blit=True,
    )

    # 保存 GIF
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    writer = animation.PillowWriter(fps=fps, bitrate=500)
    ani.save(save_path, writer=writer)
    print(f"[info] 动画已保存至: {save_path}")

    plt.close(fig)


def plot_chaos_comparison(
    results_a: dict,
    results_b: dict,
    save_path: str = None,
):
    """
    并排对比两组模拟结果，展示混沌特性

    参数:
        results_a: 基准结果 {'t_array': ..., 'Y_array': ..., 'config': ...}
        results_b: 扰动结果 {'t_array': ..., 'Y_array': ..., 'config': ...}
        save_path: 保存路径
    """
    setup_dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    datasets = [
        (axes[0], results_a, "基准轨道"),
        (axes[1], results_b, "微扰轨道"),
    ]

    for ax, data, label in datasets:
        t_arr = data["t_array"]
        Y_arr = data["Y_array"]
        cfg = data["config"]
        N = Y_arr.shape[0]

        state = Y_arr.reshape(N, 3, 4)
        traj = state[:, :, :2]

        for i in range(3):
            ax.plot(traj[:, i, 0], traj[:, i, 1],
                    color=BODY_COLORS[i], linewidth=0.7, alpha=0.8)

        # 标记终点
        final_pos = traj[-1]
        for i in range(3):
            ax.scatter(final_pos[i, 0], final_pos[i, 1],
                       color=BODY_COLORS[i], s=60, marker="s",
                       edgecolors="white", linewidths=0.8, zorder=15)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title(f"{label}\n{cfg.name}", fontsize=11, fontweight="bold")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.margins(0.15)

    fig.suptitle("混沌系统的蝴蝶效应 — 初始条件微小差异导致轨迹完全偏离",
                 fontsize=13, fontweight="bold", y=1.02)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, facecolor=BG_COLOR, edgecolor="none", bbox_inches="tight")
        print(f"[info] 对比图已保存至: {save_path}")

    plt.close(fig)


def plot_energy(
    t_array: np.ndarray,
    Y_array: np.ndarray,
    config: SimConfig,
    save_path: str = None,
):
    """
    绘制能量随时间变化图（用于验证能量守恒）

    参数:
        t_array: shape (N,) 时间数组
        Y_array: shape (N, 12) 状态数组
        config: 模拟配置
        save_path: 保存路径
    """
    setup_dark_style()
    from three_body import ThreeBodySystem
    system = ThreeBodySystem(config.masses, config.G, config.softening)

    N = Y_array.shape[0]
    kinetic = np.zeros(N, dtype=np.float64)
    potential = np.zeros(N, dtype=np.float64)
    total = np.zeros(N, dtype=np.float64)

    for j in range(N):
        e = system.compute_energy(Y_array[j])
        kinetic[j] = e["kinetic"]
        potential[j] = e["potential"]
        total[j] = e["total"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_array, kinetic, color="#E74C3C", linewidth=1.0, label="动能 T", alpha=0.8)
    ax.plot(t_array, potential, color="#3498DB", linewidth=1.0, label="势能 U", alpha=0.8)
    ax.plot(t_array, total, color="#2ECC71", linewidth=1.8, label="总能量 E")

    # 计算能量漂移
    e0 = total[0]
    drift = np.abs(total - e0) / np.abs(e0) * 100
    max_drift = np.max(drift)

    ax.set_xlabel("时间 t")
    ax.set_ylabel("能量")
    ax.set_title(f"能量随时间变化 — {config.name}\n"
                 f"最大能量漂移: {max_drift:.4f}%",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, facecolor=BG_COLOR, edgecolor="none")
        print(f"[info] 能量图已保存至: {save_path}")

    plt.close(fig)
    return max_drift
