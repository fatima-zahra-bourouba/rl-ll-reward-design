#!/usr/bin/env python3
"""
Record a reference motion clip (qpos/qvel over time) into a .npz file.

This lets you bootstrap DeepMimic-style imitation by first training/obtaining an
"expert" policy (or any controller), then recording one or more rollouts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import A2C, PPO, SAC, TD3

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FRAMEWORK_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from llm_rl_framework.envs.hurdle_humanoid import HurdleHumanoidEnv
from llm_rl_framework.rewards.manual_phased_reward import ManualPhasedReward


def _load_model(path: Path, algo: str):
    loaders = {"ppo": PPO, "a2c": A2C, "sac": SAC, "td3": TD3}
    name = algo.lower().strip()
    if name not in loaders:
        raise ValueError(f"Unknown algo {algo!r}. Choose one of {list(loaders)}")
    return loaders[name].load(str(path))


def main() -> int:
    p = argparse.ArgumentParser(description="Record qpos/qvel reference motion to .npz")
    p.add_argument("model_path", type=Path, help="Path to model.zip")
    p.add_argument("--algo", type=str, required=True, choices=("ppo", "a2c", "sac", "td3"))
    p.add_argument("--out", type=Path, required=True, help="Output .npz path")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=2000, help="Max steps to record")
    p.add_argument("--max-episode-steps", type=int, default=1000)
    p.add_argument(
        "--no-manual-reward",
        action="store_true",
        help="Match training runs that used vanilla Humanoid reward.",
    )
    args = p.parse_args()

    model = _load_model(args.model_path, args.algo)
    reward_mod = None if args.no_manual_reward else ManualPhasedReward()
    env = HurdleHumanoidEnv(reward_module=reward_mod)
    env = TimeLimit(env, max_episode_steps=args.max_episode_steps)

    obs, _ = env.reset(seed=args.seed)
    qpos_list: list[np.ndarray] = []
    qvel_list: list[np.ndarray] = []

    for _ in range(int(args.steps)):
        action, _ = model.predict(obs, deterministic=True)
        obs, _r, terminated, truncated, _info = env.step(action)
        qpos_list.append(np.asarray(env.unwrapped.data.qpos, dtype=np.float64).copy())
        qvel_list.append(np.asarray(env.unwrapped.data.qvel, dtype=np.float64).copy())
        if terminated or truncated:
            break

    dt = float(env.unwrapped.dt)
    env.close()

    qpos = np.stack(qpos_list, axis=0)
    qvel = np.stack(qvel_list, axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, qpos=qpos, qvel=qvel, dt=dt)
    print(f"Wrote reference motion: {args.out} (T={qpos.shape[0]}, dt={dt})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

