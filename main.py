"""
三体问题数值模拟 — 主入口

使用 RK4 方法模拟三个天体在引力作用下的运动，
通过对比 Figure-8 周期轨道与其微扰版本展示混沌特性，
并生成静态轨迹图、GIF 动画和能量分析图。

用法:
    python main.py
"""

import os
import sys
import time

# 修复 Windows 下 GBK 编码问题
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

import numpy as np

from three_body import ThreeBodySystem, rk4_integrate
from config import (
    SimConfig,
    figure8_orbit,
    perturbed_figure8,
    random_config,
    two_body_config,
)
from visualize import (
    plot_trajectories,
    create_animation,
    plot_chaos_comparison,
    plot_energy,
)


# 输出目录
OUTPUT_DIR = Path("output")


def run_simulation(config: SimConfig, sample_every: int = 1) -> dict:
    """
    执行完整模拟流程

    参数:
        config: 模拟配置
        sample_every: 动画帧采样间隔

    返回:
        dict: {'t_array', 'Y_array', 'config'}
    """
    system = ThreeBodySystem(config.masses, config.G, config.softening)
    Y0 = config.get_Y0()

    print(f"\n{'='*60}")
    print(f"  场景: {config.name}")
    print(f"  质量: {config.masses}")
    print(f"  模拟时间: t ∈ [0, {config.t_max}]")
    print(f"  积分步长: dt = {config.dt}")
    print(f"  总步数: {int(config.t_max / config.dt):,}")
    print(f"{'='*60}")

    t_start = time.perf_counter()
    t_array, Y_array = rk4_integrate(
        system.ode_rhs,
        (0.0, config.t_max),
        Y0,
        dt=config.dt,
        progress=True,
        sample_every=sample_every,
    )
    t_elapsed = time.perf_counter() - t_start
    print(f"  积分耗时: {t_elapsed:.2f}s, 保存帧数: {len(t_array)}")

    # 计算能量漂移
    energies = np.array([system.compute_energy(Y_array[j])["total"] for j in range(len(Y_array))])
    e0 = energies[0]
    max_drift = np.max(np.abs(energies - e0) / np.abs(e0)) * 100
    print(f"  最大能量漂移: {max_drift:.4f}%")

    return {
        "t_array": t_array,
        "Y_array": Y_array,
        "config": config,
    }


def main():
    """主函数：运行所有模拟场景并生成可视化产物"""
    print("╔══════════════════════════════════════════════════════╗")
    print("║     三体问题数值模拟 — Runge-Kutta 方法             ║")
    print("║     Three-Body Problem Numerical Simulation         ║")
    print("╚══════════════════════════════════════════════════════╝")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ========== 0. 两体退化测试 ==========
    print("\n" + "=" * 60)
    print("  ◉ 阶段 0: 两体退化测试（验证 RK4 正确性）")
    print("=" * 60)
    config_2body = two_body_config()
    result_2body = run_simulation(config_2body, sample_every=10)
    plot_trajectories(
        result_2body["t_array"], result_2body["Y_array"], config_2body,
        title="两体退化测试",
        save_path=str(OUTPUT_DIR / "two_body_test.png"),
    )
    plot_energy(
        result_2body["t_array"], result_2body["Y_array"], config_2body,
        save_path=str(OUTPUT_DIR / "two_body_energy.png"),
    )

    # ========== 1. Figure-8 周期轨道 ==========
    print("\n" + "=" * 60)
    print("  ◉ 阶段 1: Figure-8 周期轨道（基准场景）")
    print("=" * 60)
    config_fig8 = figure8_orbit()
    result_fig8 = run_simulation(config_fig8, sample_every=10)

    plot_trajectories(
        result_fig8["t_array"], result_fig8["Y_array"], config_fig8,
        title="三体问题周期解",
        save_path=str(OUTPUT_DIR / "figure8_trajectory.png"),
    )

    plot_energy(
        result_fig8["t_array"], result_fig8["Y_array"], config_fig8,
        save_path=str(OUTPUT_DIR / "figure8_energy.png"),
    )

    create_animation(
        result_fig8["t_array"], result_fig8["Y_array"], config_fig8,
        save_path=str(OUTPUT_DIR / "figure8.gif"),
        fps=20, trail_length=150, step_skip=6,
        show_energy=True,
    )

    # ========== 2. 微扰 Figure-8 ==========
    print("\n" + "=" * 60)
    print("  ◉ 阶段 2: 微扰 Figure-8（混沌演示）")
    print("=" * 60)
    config_perturbed = perturbed_figure8(epsilon=1e-2)
    result_perturbed = run_simulation(config_perturbed, sample_every=10)

    plot_trajectories(
        result_perturbed["t_array"], result_perturbed["Y_array"], config_perturbed,
        title="微扰三体问题",
        save_path=str(OUTPUT_DIR / "perturbed_trajectory.png"),
    )

    create_animation(
        result_perturbed["t_array"], result_perturbed["Y_array"], config_perturbed,
        save_path=str(OUTPUT_DIR / "perturbed.gif"),
        fps=20, trail_length=150, step_skip=6,
        show_energy=True,
    )

    # ========== 3. 混沌对比图 ==========
    print("\n" + "=" * 60)
    print("  ◉ 阶段 3: 混沌对比图")
    print("=" * 60)
    plot_chaos_comparison(
        result_fig8, result_perturbed,
        save_path=str(OUTPUT_DIR / "chaos_comparison.png"),
    )

    # ========== 4. 随机初始条件 ==========
    print("\n" + "=" * 60)
    print("  ◉ 阶段 4: 随机初始条件")
    print("=" * 60)
    config_random = random_config(seed=42)
    result_random = run_simulation(config_random, sample_every=10)

    plot_trajectories(
        result_random["t_array"], result_random["Y_array"], config_random,
        title="随机三体运动",
        save_path=str(OUTPUT_DIR / "random_trajectory.png"),
    )

    create_animation(
        result_random["t_array"], result_random["Y_array"], config_random,
        save_path=str(OUTPUT_DIR / "random.gif"),
        fps=20, trail_length=100, step_skip=3,
        show_energy=True,
    )

    # ========== 完成 ==========
    print("\n" + "=" * 60)
    print("  ✓ 所有模拟完成！")
    print("=" * 60)
    print("\n输出文件列表:")
    output_files = sorted(OUTPUT_DIR.glob("*"))
    for f in output_files:
        size_kb = f.stat().st_size / 1024
        print(f"  • {f.name} ({size_kb:.1f} KB)")

    print("\n请查看 output/ 目录中的可视化结果。")


if __name__ == "__main__":
    main()
