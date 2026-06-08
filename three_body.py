"""
三体问题核心模块

包含:
  - ThreeBodySystem: 三体系统 ODE 右端函数
  - rk4_step / rk4_integrate: RK4 积分器
  - compute_energy: 系统能量计算（用于验证守恒性）
"""

import numpy as np
from typing import Callable


class ThreeBodySystem:
    """三体系统，封装质量、引力常数和 ODE 右端函数"""

    def __init__(self, masses: np.ndarray, G: float = 1.0, softening: float = 1e-3):
        """
        参数:
            masses: shape (3,) — 三个天体的质量
            G: 万有引力常数（可设为 1 以简化）
            softening: 软化因子，防止距离为零时数值发散
        """
        if masses.shape != (3,):
            raise ValueError(f"masses 形状必须为 (3,)，实际为 {masses.shape}")
        self.masses = masses.astype(np.float64)
        self.G = G
        self.softening = softening
        # 预计算质量乘积 G*m_i*m_j，避免重复计算
        self._Gm = self.G * self.masses  # shape (3,)

    def ode_rhs(self, t: float, Y: np.ndarray) -> np.ndarray:
        """
        计算 ODE 右端函数 dY/dt

        状态向量 Y (12维):
            [x0, y0, vx0, vy0, x1, y1, vx1, vy1, x2, y2, vx2, vy2]

        返回 dY/dt (12维):
            [vx0, vy0, ax0, ay0, vx1, vy1, ax1, ay1, vx2, y2, ax2, ay2]
        """
        Y = Y.astype(np.float64)
        # 重塑为 (3, 4): 每行 [x, y, vx, vy]
        state = Y.reshape(3, 4)
        positions = state[:, :2]   # shape (3, 2)
        velocities = state[:, 2:]  # shape (3, 2)

        # 计算加速度
        accelerations = np.zeros((3, 2), dtype=np.float64)

        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                # 从 j 指向 i 的位移向量
                dr = positions[i] - positions[j]  # shape (2,)
                # 含软化因子的距离
                r = np.sqrt(np.sum(dr * dr) + self.softening ** 2)
                # 加速度贡献: G * m_j * (r_j - r_i) / r^3
                accelerations[i] += -self.G * self.masses[j] * dr / (r ** 3)

        # 组装导数向量
        dYdt = np.zeros(12, dtype=np.float64)
        dYdt = dYdt.reshape(3, 4)
        dYdt[:, :2] = velocities      # dx/dt = vx, dy/dt = vy
        dYdt[:, 2:] = accelerations   # dvx/dt = ax, dvy/dt = ay

        return dYdt.reshape(12)

    def compute_energy(self, Y: np.ndarray) -> dict:
        """
        计算系统总能量

        参数:
            Y: shape (12,) 状态向量

        返回:
            dict: {'kinetic': 动能, 'potential': 势能, 'total': 总能量}
        """
        state = Y.reshape(3, 4)
        positions = state[:, :2]
        velocities = state[:, 2:]

        # 动能: T = 1/2 * sum(m_i * v_i^2)
        v_sq = np.sum(velocities ** 2, axis=1)  # shape (3,)
        kinetic = 0.5 * np.sum(self.masses * v_sq)

        # 势能: U = -sum_{i<j} G * m_i * m_j / r_ij
        potential = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                dr = positions[i] - positions[j]
                r = np.sqrt(np.sum(dr * dr) + self.softening ** 2)
                potential -= self.G * self.masses[i] * self.masses[j] / r

        return {
            'kinetic': kinetic,
            'potential': potential,
            'total': kinetic + potential,
        }


def rk4_step(func: Callable, t: float, Y: np.ndarray, dt: float) -> np.ndarray:
    """
    单步经典 RK4 积分

    参数:
        func: ODE 右端函数 func(t, Y) -> dY/dt
        t: 当前时间
        Y: 当前状态向量
        dt: 时间步长

    返回:
        下一时刻的状态向量 Y_{n+1}
    """
    k1 = func(t, Y)
    k2 = func(t + dt / 2, Y + dt * k1 / 2)
    k3 = func(t + dt / 2, Y + dt * k2 / 2)
    k4 = func(t + dt, Y + dt * k3)
    return Y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def rk4_integrate(
    func: Callable,
    t_span: tuple[float, float],
    Y0: np.ndarray,
    dt: float = 0.001,
    progress: bool = False,
    sample_every: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    使用经典 RK4 进行完整积分

    参数:
        func: ODE 右端函数 func(t, Y) -> dY/dt
        t_span: (t_start, t_end)
        Y0: 初始状态向量 shape (12,)
        dt: 时间步长
        progress: 是否显示进度条
        sample_every: 每隔多少步保存一次结果（用于减少 GIF 帧数）

    返回:
        t_array: shape (N,) 保存的时间点
        Y_array: shape (N, 12) 保存的状态向量
    """
    t_start, t_end = t_span
    n_steps = int(np.ceil((t_end - t_start) / dt))

    # 使用列表收集结果（避免预分配数组边界问题）
    t_list = []
    Y_list = []

    t = t_start
    Y = Y0.copy().astype(np.float64)
    t_list.append(t)
    Y_list.append(Y)

    iterator = range(1, n_steps + 1)
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="RK4 积分中", unit="步")
        except ImportError:
            pass

    for step in iterator:
        Y = rk4_step(func, t, Y, dt)
        t = t_start + step * dt

        if step % sample_every == 0:
            t_list.append(t)
            Y_list.append(Y)

    # 确保最后一步被保存
    if len(t_list) == 0 or not np.allclose(t_list[-1], t):
        t_list.append(t)
        Y_list.append(Y)

    return np.array(t_list, dtype=np.float64), np.array(Y_list, dtype=np.float64)
