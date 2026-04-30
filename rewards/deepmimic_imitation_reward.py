"""
DeepMimic-style imitation reward for MuJoCo Humanoid.

This is intentionally model-agnostic: it compares current MuJoCo state
(``MjData.qpos/qvel``) to a reference motion clip sampled at the current
simulation time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from llm_rl_framework.rewards.base_reward import BaseReward


@dataclass(frozen=True)
class ReferenceMotion:
    qpos: NDArray[np.floating]  # shape: (T, nq)
    qvel: NDArray[np.floating]  # shape: (T, nv)
    dt: float

    @property
    def T(self) -> int:  # noqa: N802 - keep DeepMimic naming
        return int(self.qpos.shape[0])


def load_reference_motion(path: str | Path) -> ReferenceMotion:
    """
    Load a reference motion from ``.npz`` with keys: ``qpos``, ``qvel``, ``dt``.
    """
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        qpos = np.asarray(z["qpos"], dtype=np.float64)
        qvel = np.asarray(z["qvel"], dtype=np.float64)
        dt = float(np.asarray(z["dt"]).item())
    if qpos.ndim != 2 or qvel.ndim != 2:
        raise ValueError("Reference motion must have qpos/qvel shaped (T, D)")
    if qpos.shape[0] != qvel.shape[0]:
        raise ValueError("Reference motion qpos and qvel must have same T")
    if dt <= 0:
        raise ValueError("Reference motion dt must be > 0")
    return ReferenceMotion(qpos=qpos, qvel=qvel, dt=dt)


class DeepMimicImitationReward(BaseReward):
    """
    A simple DeepMimic-inspired reward:

    r = w_pose * exp(-k_pose * ||qpos - qpos_ref||^2)
      + w_vel  * exp(-k_vel  * ||qvel - qvel_ref||^2)
      + w_alive * healthy_reward_value

    This is a starting point; you can extend it with end-effector terms,
    root alignment, phase variables, etc.
    """

    def __init__(
        self,
        reference: ReferenceMotion,
        *,
        w_pose: float = 1.0,
        w_vel: float = 0.1,
        w_alive: float = 0.02,
        k_pose: float = 2.0,
        k_vel: float = 0.1,
        cyclic: bool = True,
    ) -> None:
        self.reference = reference
        self.w_pose = float(w_pose)
        self.w_vel = float(w_vel)
        self.w_alive = float(w_alive)
        self.k_pose = float(k_pose)
        self.k_vel = float(k_vel)
        self.cyclic = bool(cyclic)

    def set_params(self, params: dict[str, Any]) -> None:
        # Allow adaptive tuning of scalars without rebuilding envs.
        for k, v in params.items():
            if not hasattr(self, k):
                continue
            if k in {"reference"}:
                continue
            setattr(self, k, float(v) if isinstance(v, (int, float, np.number)) else v)

    def _ref_index(self, sim_time: float) -> int:
        if self.reference.T <= 1:
            return 0
        idx = int(np.floor(sim_time / self.reference.dt))
        if self.cyclic:
            return int(idx % self.reference.T)
        return int(np.clip(idx, 0, self.reference.T - 1))

    def calculate(
        self,
        data: Any,
        action: NDArray[np.floating],
        info: dict[str, Any],
    ) -> float:
        sim_time = float(info.get("sim_time", getattr(data, "time", 0.0)))
        t = self._ref_index(sim_time)

        qpos = np.asarray(data.qpos, dtype=np.float64)
        qvel = np.asarray(data.qvel, dtype=np.float64)
        qpos_ref = np.asarray(self.reference.qpos[t], dtype=np.float64)
        qvel_ref = np.asarray(self.reference.qvel[t], dtype=np.float64)

        # Squared L2 distances (model must match reference dims).
        pose_err = float(np.sum(np.square(qpos - qpos_ref)))
        vel_err = float(np.sum(np.square(qvel - qvel_ref)))

        r_pose = self.w_pose * float(np.exp(-self.k_pose * pose_err))
        r_vel = self.w_vel * float(np.exp(-self.k_vel * vel_err))
        alive = float(info.get("healthy_reward_value", 0.0))
        r_alive = self.w_alive * alive

        return r_pose + r_vel + r_alive

