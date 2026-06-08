"""
配置参数和初始条件

包含:
  - SimConfig: 单次模拟的配置数据类
  - figure8_orbit(): Figure-8 周期轨道初始条件
  - perturbed_figure8(): 微扰 Figure-8 初始条件
  - random_config(): 随机初始条件
  - two_body_config(): 两体退化测试初始条件
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class SimConfig:
    """单次模拟的配置"""
    masses: np.ndarray           # shape (3,) — 三个天体质量
    initial_positions: np.ndarray # shape (3, 2) — 初始位置
    initial_velocities: np.ndarray # shape (3, 2) — 初始速度
    G: float = 1.0               # 万有引力常数
    dt: float = 0.001            # 积分步长
    t_max: float = 10.0          # 总模拟时间
    softening: float = 1e-3      # 软化因子
    name: str = "unknown"        # 场景名称

    def get_Y0(self) -> np.ndarray:
        """
        从位置和速度组装 12 维初始状态向量

        返回:
            Y0: shape (12,) — [x0,y0,vx0,vy0, x1,y1,vx1,vy1, x2,y2,vx2,vy2]
        """
        Y0 = np.zeros(12, dtype=np.float64)
        state = Y0.reshape(3, 4)
        state[:, :2] = self.initial_positions
        state[:, 2:] = self.initial_velocities
        return Y0


def figure8_orbit() -> SimConfig:
    """
    Figure-8 周期轨道（Chenciner & Montgomery, 2000）

    三个质量相等的天体沿 "8" 字形轨迹做周期性运动。
    这是三体问题中少数已知的稳定周期解之一。
    轨道周期 T ≈ 6.3259。

    初始条件来源于 Simó 的数值发现。
    """
    masses = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    positions = np.array([
        [-0.97000436,  0.24308753],
        [ 0.97000436, -0.24308753],
        [ 0.0,          0.0       ],
    ], dtype=np.float64)

    velocities = np.array([
        [ 0.466203685,  0.43236573],
        [ 0.466203685,  0.43236573],
        [-0.93240737,  -0.86473146],
    ], dtype=np.float64)

    return SimConfig(
        masses=masses,
        initial_positions=positions,
        initial_velocities=velocities,
        G=1.0,
        dt=0.001,
        t_max=5.0 * 6.3259,  # 模拟约 5 个周期
        name="Figure-8 周期轨道",
    )


def perturbed_figure8(epsilon: float = 1e-4) -> SimConfig:
    """
    在 Figure-8 初始条件上对第 2 个天体的 x 方向速度做微小扰动

    该场景用于演示混沌系统的"蝴蝶效应"：
    初始速度仅相差 10^-4 量级，但长时间后轨迹完全偏离。

    参数:
        epsilon: 扰动大小
    """
    config = figure8_orbit()
    # 对第二个天体的 vx 做微小扰动
    config.initial_velocities[1, 0] += epsilon
    config.name = f"微扰 Figure-8 (ε={epsilon})"
    return config


def random_config(seed: int = 42) -> SimConfig:
    """
    随机生成初始条件

    天体初始位置在正三角形的顶点附近随机扰动，确保不会初始碰撞。
    质量在合理范围内随机采样，初始速度满足质心速度为零。

    参数:
        seed: 随机种子，确保结果可复现
    """
    rng = np.random.default_rng(seed)

    # 随机质量 [0.8, 1.5]
    masses = rng.uniform(0.8, 1.5, size=3).astype(np.float64)

    # 初始位置：等边三角形顶点 + 随机扰动（确保天体间距足够大）
    # 等边三角形外接圆半径 R = 1.5
    R = 1.5
    angles = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
    positions = np.column_stack([R * np.cos(angles), R * np.sin(angles)])
    # 添加小随机扰动
    positions += rng.uniform(-0.3, 0.3, size=(3, 2)).astype(np.float64)

    # 随机初始速度：切向速度 + 随机扰动（确保总动量约为零）
    v_mag = 0.6
    velocities = np.column_stack([-v_mag * np.sin(angles), v_mag * np.cos(angles)])
    velocities += rng.uniform(-0.2, 0.2, size=(3, 2)).astype(np.float64)

    # 将系统总动量严格归零（避免整体漂移）
    total_momentum = np.sum(masses[:, np.newaxis] * velocities, axis=0)
    total_mass = np.sum(masses)
    velocities -= total_momentum / total_mass

    return SimConfig(
        masses=masses,
        initial_positions=positions,
        initial_velocities=velocities,
        G=1.0,
        dt=0.0005,          # 更小的步长以处理可能的近距离接触
        t_max=10.0,
        softening=5e-3,     # 稍大的软化因子，增强数值稳定性
        name=f"随机初始条件 (seed={seed})",
    )


def two_body_config() -> SimConfig:
    """
    两体退化测试配置

    将第三个天体的质量设为 0（不影响前两个天体），
    前两个天体构成椭圆轨道两体系统。
    用于验证 RK4 积分器对已知解析解的正确性。
    """
    masses = np.array([1.0, 1.0, 0.0], dtype=np.float64)

    # 两个天体在 y 轴上对称放置，x 方向有切向速度
    positions = np.array([
        [ 0.0,  0.5],
        [ 0.0, -0.5],
        [ 5.0,  5.0],  # 零质量天体放在远处不影响
    ], dtype=np.float64)

    velocities = np.array([
        [ 0.5,  0.0],
        [-0.5,  0.0],
        [ 0.0,  0.0],
    ], dtype=np.float64)

    return SimConfig(
        masses=masses,
        initial_positions=positions,
        initial_velocities=velocities,
        G=1.0,
        dt=0.001,
        t_max=20.0,
        name="两体退化测试",
    )
