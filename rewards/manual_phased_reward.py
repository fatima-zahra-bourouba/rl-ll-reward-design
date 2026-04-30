"""
Hand-designed phased reward for the hurdle humanoid.

BUG FIX: No longer calls _geom_contact() — reads pre-computed contact flag
from info["hurdle_contact"] instead, avoiding a duplicate full contact scan
every step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from llm_rl_framework.rewards.base_reward import BaseReward


class ManualPhasedReward(BaseReward):
    """
    Three behavioral regimes (by along-track distance to the hurdle):

    1. Far   — emphasize forward x velocity minus control cost.
    2. Near  — emphasize upward root velocity + standing height + forward momentum.
    3. Past  — encourage continued running after clearing the hurdle.

    Contact with the hurdle geom triggers an immediate large penalty that
    dominates all other terms.

    Distance convention (matches info["hurdle_dist"]):
        positive  => hurdle center is still ahead (+X)
        negative  => humanoid has passed the hurdle
    """

    def __init__(
        self,
        *,
        forward_reward_weight: float = 3.0,
        ctrl_cost_weight: float = 0.1,
        healthy_reward: float = 5.0,
        contact_penalty: float = -5.0,
        far_distance_threshold: float = 1.25,
        near_distance_upper: float = 1.25,
        near_distance_lower: float = -0.35,
        vertical_velocity_weight: float = 2.0,
        clearance_height_weight: float = 1.5,
        reference_root_z: float = 1.25,
        past_hurdle_forward_weight: float = 1.0,
    ) -> None:
        self._forward_w = forward_reward_weight
        self._ctrl_w = ctrl_cost_weight
        self._healthy = healthy_reward
        self._contact_penalty = contact_penalty
        self._far_th = far_distance_threshold
        self._near_hi = near_distance_upper
        self._near_lo = near_distance_lower
        self._vz_w = vertical_velocity_weight
        self._hz_w = clearance_height_weight
        self._z_ref = reference_root_z
        self._past_fwd_w = past_hurdle_forward_weight

        # Exposed as a dict so VecEnv.get_attr("reward_params") works
        self.params: dict[str, float] = {}

    def set_params(self, params: dict[str, Any]) -> None:
        """Update scalar parameters in-place (used by LLM reward tuning)."""
        for k, v in params.items():
            if not hasattr(self, k):
                continue
            if isinstance(v, (int, float, np.number)):
                setattr(self, k, float(v))
                self.params[k] = float(v)

    def calculate(
        self,
        data: Any,
        action: NDArray[np.floating],
        info: dict[str, Any],
    ) -> float:
        # BUG FIX: Read pre-computed contact flag from info.
        # Previously called _geom_contact(data, gid) here which rescanned all
        # contacts even though the env already did this before calling calculate().
        # Support both key names for backwards compatibility.
        contact = info.get("hurdle_contact", info.get("hurdle_contact_step", False))
        if contact:
            return float(self._contact_penalty)

        ctrl_cost = float(self._ctrl_w * np.sum(np.square(action)))
        healthy = float(info.get("healthy_reward_value", self._healthy))
        x_vel = float(info["x_velocity"])

        # Support both clean alias and legacy key name
        signed_dist = float(
            info.get("hurdle_dist", info.get("hurdle_signed_distance", 10.0))
        )
        root_z = float(info.get("root_height", info.get("root_z", 1.0)))
        root_vz = float(info.get("root_vz", info.get("root_linvel_z", 0.0)))

        # Phase A: Far from the hurdle — standard forward locomotion
        if signed_dist > self._far_th:
            forward = self._forward_w * x_vel
            return forward + healthy - ctrl_cost

        # Phase B: Jump zone (approach + flight window)
        if self._near_lo < signed_dist <= self._near_hi:
            forward = 0.9 * self._forward_w * x_vel
            vertical = self._vz_w * max(0.0, root_vz)
            height = self._hz_w * max(0.0, root_z - self._z_ref)
            return forward + vertical + height + healthy - ctrl_cost

        # Phase C: Past the hurdle — encourage continued running
        forward = self._past_fwd_w * self._forward_w * x_vel
        return forward + healthy - ctrl_cost