"""
Factory for Stable-Baselines3 policy-gradient / actor-critic algorithms.

Keeping constructors in one module makes ``train.py`` small and lets you add
hyperparameter grids or registry entries without touching the rollout loop.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from stable_baselines3 import A2C, PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import VecEnv


def build_sb3_model(
    algo: str,
    env: VecEnv,
    *,
    tensorboard_log: str | None,
    seed: int,
    learning_rate: float,
    verbose: int = 1,
) -> Any:
    """
    Instantiate a SB3 model on the given vectorized environment.

    Args:
        algo: One of ``ppo``, ``sac``, ``td3``, ``a2c`` (case-insensitive).
        env: ``VecEnv`` (e.g. ``SubprocVecEnv`` / ``DummyVecEnv``).
        tensorboard_log: Root directory for TB writers, or ``None`` to disable.
        seed: RNG seed forwarded to SB3.
        learning_rate: Optimizer step size (algorithm-specific interpretation).
        verbose: SB3 logging verbosity.

    Returns:
        An untrained SB3 algorithm instance (call ``.learn`` on it).
    """
    name = algo.lower().strip()
    common: dict[str, Any] = {
        "verbose": verbose,
        "seed": seed,
        "tensorboard_log": tensorboard_log,
        "device": "auto",
    }

    if name in {"ppo", "deepmimic"}:
        return PPO(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            **common,
        )

    if name == "a2c":
        return A2C(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            gamma=0.99,
            n_steps=5,
            **common,
        )

    if name == "sac":
        return SAC(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            buffer_size=300_000,
            learning_starts=5_000,
            batch_size=256,
            gamma=0.99,
            tau=0.005,
            train_freq=1,
            gradient_steps=1,
            **common,
        )

    if name == "td3":
        n_actions = int(env.action_space.shape[-1])
        action_noise = NormalActionNoise(
            mean=np.zeros(n_actions, dtype=np.float32),
            sigma=0.1 * np.ones(n_actions, dtype=np.float32),
        )
        return TD3(
            "MlpPolicy",
            env,
            action_noise=action_noise,
            learning_rate=learning_rate,
            buffer_size=300_000,
            learning_starts=5_000,
            batch_size=256,
            gamma=0.99,
            tau=0.005,
            train_freq=1,
            gradient_steps=1,
            policy_delay=2,
            **common,
        )

    supported = ", ".join(["ppo", "deepmimic", "a2c", "sac", "td3"])
    raise ValueError(f"Unknown algorithm {algo!r}. Choose one of: {supported}")


def list_supported_algorithms() -> tuple[str, ...]:
    """Human-readable names accepted by :func:`build_sb3_model`."""
    return ("ppo", "deepmimic", "a2c", "sac", "td3")
