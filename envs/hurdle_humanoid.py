"""
Humanoid-v4 variant with a static hurdle in the MuJoCo model and extra
observation features for research (distance to the obstacle).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.envs.mujoco import humanoid_v4 as humanoid_v4_module
from gymnasium.envs.mujoco import mujoco_env as mujoco_env_module
from gymnasium.spaces import Box
from numpy.typing import NDArray

HumanoidEnv = humanoid_v4_module.HumanoidEnv
DEFAULT_CAMERA_CONFIG = humanoid_v4_module.DEFAULT_CAMERA_CONFIG
mass_center = humanoid_v4_module.mass_center

F = TypeVar("F", bound=Callable[..., Any])

HURDLE_CENTER_X: float = 3.0
_CUSTOM_XML_SENTINEL = "__LLM_RL_FRAMEWORK_HURDLE_HUMANOID_XML__"


def geom_contacts_id(data: Any, geom_id: int) -> bool:
    """Return True if geom_id appears in any active MuJoCo contact."""
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 == geom_id or c.geom2 == geom_id:
            return True
    return False


def _asset_xml_path() -> Path:
    return (Path(__file__).resolve().parent / "assets" / "humanoid_hurdle.xml").resolve()


def _patched_expand_model_path(original: Callable[[str], str], model_path: str) -> str:
    if model_path == _CUSTOM_XML_SENTINEL:
        p = _asset_xml_path()
        if not p.is_file():
            raise OSError(
                f"Missing hurdle model XML at {p}. Run: "
                "python scripts/fetch_humanoid_hurdle_xml.py"
            )
        return str(p)
    return original(model_path)


def _with_expand_model_path_patch(fn: F) -> F:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        original = mujoco_env_module.expand_model_path
        mujoco_env_module.expand_model_path = functools.partial(
            _patched_expand_model_path, original
        )
        try:
            return fn(*args, **kwargs)
        finally:
            mujoco_env_module.expand_model_path = original

    return wrapper  # type: ignore[return-value]


class HurdleHumanoidEnv(HumanoidEnv):
    """
    Humanoid-v4 with a static box hurdle and a pluggable reward module.

    Changes vs original:
    - Standardized info dict with clean key aliases for LLM reward functions.
    - info_keys property so EurekaRewardGenerator can advertise available signals.
    - set_reward_module() for hot-swapping reward modules during training.
    - reward_params property for VecEnv introspection.
    - BUG FIX: hurdle_episode_success is now inside the info dict, not appended after.
    """

    def __init__(
        self,
        reward_module: Any | None = None,
        forward_reward_weight: float = 1.25,
        ctrl_cost_weight: float = 0.1,
        healthy_reward: float = 5.0,
        terminate_when_unhealthy: bool = True,
        healthy_z_range: tuple[float, float] = (1.0, 2.0),
        reset_noise_scale: float = 1e-2,
        exclude_current_positions_from_observation: bool = True,
        **kwargs: Any,
    ) -> None:
        utils.EzPickle.__init__(
            self,
            reward_module,
            forward_reward_weight,
            ctrl_cost_weight,
            healthy_reward,
            terminate_when_unhealthy,
            healthy_z_range,
            reset_noise_scale,
            exclude_current_positions_from_observation,
            **kwargs,
        )

        self.reward_module = reward_module

        self._forward_reward_weight = forward_reward_weight
        self._ctrl_cost_weight = ctrl_cost_weight
        self._healthy_reward = healthy_reward
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_z_range = healthy_z_range
        self._reset_noise_scale = reset_noise_scale
        self._exclude_current_positions_from_observation = (
            exclude_current_positions_from_observation
        )

        base_dim = 376 if exclude_current_positions_from_observation else 378
        augmented_dim = base_dim + 1
        observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(augmented_dim,),
            dtype=np.float64,
        )

        @_with_expand_model_path_patch
        def _build_mujoco_env() -> None:
            MujocoEnv.__init__(
                self,
                _CUSTOM_XML_SENTINEL,
                5,
                observation_space=observation_space,
                default_camera_config=DEFAULT_CAMERA_CONFIG,
                **kwargs,
            )

        _build_mujoco_env()

        import mujoco

        self.hurdle_geom_id: int = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "hurdle",
        )
        if self.hurdle_geom_id < 0:
            raise ValueError(
                "Geom named 'hurdle' not found in model. Regenerate XML with "
                "scripts/fetch_humanoid_hurdle_xml.py"
            )

        self._hit_hurdle: bool = False
        self._passed_plane: bool = False

    # ------------------------------------------------------------------
    # New properties / methods for Eureka integration
    # ------------------------------------------------------------------

    @property
    def info_keys(self) -> list[str]:
        """
        All keys present in the info dict returned by step().
        EurekaRewardGenerator reads this to build the LLM prompt so it only
        references keys that actually exist.
        """
        return [
            # Velocities
            "x_velocity",
            "y_velocity",
            # Position
            "x_position",
            "y_position",
            # Hurdle signals — CLEAN ALIASES (use these in reward functions)
            "hurdle_dist",        # signed distance: positive = hurdle is ahead
            "hurdle_contact",     # bool: humanoid touched hurdle this step
            "hurdle_passed",      # bool: humanoid center has crossed hurdle plane
            # Root body state
            "root_height",        # root Z position
            "root_vz",            # root vertical velocity
            # Costs / bonuses
            "ctrl_cost",          # raw control cost (before weighting)
            "healthy_reward_value",
            # Episode-level aggregates
            "hit_hurdle_this_episode",
            "passed_hurdle_plane_this_episode",
            "hurdle_episode_success",  # passed AND not hit
            # Sim time (useful for phase-based rewards)
            "sim_time",
            # Legacy names kept for ManualPhasedReward / LLM tuner compatibility
            "hurdle_signed_distance",
            "hurdle_contact_step",
            "hurdle_geom_id",
            "root_z",
            "root_linvel_z",
            "forward_reward",
        ]

    @property
    def reward_params(self) -> dict:
        """Current reward module parameters — readable via VecEnv.get_attr."""
        if self.reward_module is not None and hasattr(self.reward_module, "params"):
            return self.reward_module.params.copy()
        return {}

    def set_reward_module(self, module: Any) -> None:
        """
        Hot-swap the reward module during training.
        Pass None to revert to the vanilla Humanoid reward.
        Safe to call via VecEnv.env_method().
        """
        self.reward_module = module

    # ------------------------------------------------------------------
    # Core env methods
    # ------------------------------------------------------------------

    def reset_model(self) -> NDArray[np.float64]:
        self._hit_hurdle = False
        self._passed_plane = False

        noise_low = -self._reset_noise_scale
        noise_high = self._reset_noise_scale

        qpos = self.init_qpos + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nq
        )
        qvel = self.init_qvel + self.np_random.uniform(
            low=noise_low, high=noise_high, size=self.model.nv
        )
        self.set_state(qpos, qvel)
        return self._get_obs()

    def step(
        self, action: NDArray[np.floating]
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        xy_position_before = mass_center(self.model, self.data)
        self.do_simulation(action, self.frame_skip)
        xy_position_after = mass_center(self.model, self.data)

        xy_velocity = (xy_position_after - xy_position_before) / self.dt
        x_velocity, y_velocity = xy_velocity

        ctrl_cost = self.control_cost(action)
        forward_reward = self._forward_reward_weight * x_velocity
        healthy_reward = self.healthy_reward

        # Contact detection done ONCE here — reward modules read from info
        hurdle_contact = geom_contacts_id(self.data, self.hurdle_geom_id)
        if hurdle_contact:
            self._hit_hurdle = True
        if xy_position_after[0] > HURDLE_CENTER_X + 0.35:
            self._passed_plane = True

        observation = self._get_obs()
        signed_dist = float(observation[-1])

        # root_linvel_z: index 5 in qvel is z linear velocity of the free joint
        root_linvel_z = float(self.data.qvel[5])
        root_z = float(self.data.qpos[2])

        episode_success = self._passed_plane and not self._hit_hurdle

        # ----------------------------------------------------------------
        # Single unified info dict.
        # Clean aliases are listed first — these are what LLM reward
        # functions should use. Legacy names kept below for backwards compat.
        # ----------------------------------------------------------------
        info: dict[str, Any] = {
            # === CLEAN ALIASES — use these in Eureka reward functions ===
            "x_velocity": x_velocity,
            "y_velocity": y_velocity,
            "hurdle_dist": signed_dist,          # positive = hurdle is ahead
            "hurdle_contact": hurdle_contact,    # bool, this step
            "hurdle_passed": self._passed_plane, # bool, crossed plane
            "root_height": root_z,
            "root_vz": root_linvel_z,
            "ctrl_cost": ctrl_cost,
            "hurdle_episode_success": episode_success,
            "sim_time": float(self.data.time),
            # === LEGACY NAMES — kept for ManualPhasedReward / LLM tuner ===
            "reward_linvel": forward_reward,
            "reward_quadctrl": -ctrl_cost,
            "reward_alive": healthy_reward,
            "x_position": xy_position_after[0],
            "y_position": xy_position_after[1],
            "distance_from_origin": float(np.linalg.norm(xy_position_after, ord=2)),
            "forward_reward": forward_reward,
            "hurdle_geom_id": self.hurdle_geom_id,
            "hurdle_signed_distance": signed_dist,    # legacy alias
            "hurdle_contact_step": hurdle_contact,    # legacy alias
            "hit_hurdle_this_episode": self._hit_hurdle,
            "passed_hurdle_plane_this_episode": self._passed_plane,
            "root_z": root_z,                         # legacy alias
            "root_linvel_z": root_linvel_z,           # legacy alias
            "healthy_reward_value": float(healthy_reward),
        }

        if self.reward_module is None:
            reward = float(forward_reward + healthy_reward - ctrl_cost)
        else:
            reward = float(self.reward_module.calculate(self.data, action, info))

        terminated = self.terminated
        truncated = False

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    def set_reward_params(self, params: dict[str, Any]) -> None:
        """Update active reward module params in-place (VecEnv-safe)."""
        if self.reward_module is None:
            return
        setter = getattr(self.reward_module, "set_params", None)
        if callable(setter):
            setter(params)

    def _hurdle_distance_obs(self) -> float:
        com_xy = mass_center(self.model, self.data)
        return float(HURDLE_CENTER_X - com_xy[0])

    def _get_obs(self) -> NDArray[np.float64]:
        base = super()._get_obs()
        hurdle_channel = np.array([self._hurdle_distance_obs()], dtype=np.float64)
        return np.concatenate((base, hurdle_channel))