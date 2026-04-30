#!/usr/bin/env python3
"""
Load a saved SB3 checkpoint and roll out the hurdle Humanoid with optional
rendering. Prints the same success / return stats as post-training eval.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FRAMEWORK_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import A2C, PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm

from llm_rl_framework.envs.hurdle_humanoid import HurdleHumanoidEnv
from llm_rl_framework.rewards.manual_phased_reward import ManualPhasedReward


def load_model(path: Path, algo: str) -> BaseAlgorithm:
    name = algo.lower()
    loaders = {"ppo": PPO, "a2c": A2C, "sac": SAC, "td3": TD3}
    if name not in loaders:
        raise ValueError(f"Unknown algo {algo}")
    return loaders[name].load(str(path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=Path, help="Path to model.zip")
    parser.add_argument("--algo", type=str, required=True, choices=("ppo", "a2c", "sac", "td3"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-manual-reward",
        action="store_true",
        help="Match training runs that used vanilla Humanoid reward.",
    )
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    model = load_model(args.model_path, args.algo)
    reward_mod = None if args.no_manual_reward else ManualPhasedReward()
    env = HurdleHumanoidEnv(reward_module=reward_mod, render_mode="human" if args.render else None)
    env = TimeLimit(env, max_episode_steps=1000)

    obs, _ = env.reset(seed=args.seed)
    returns: list[float] = []
    successes: list[bool] = []

    for _ in range(args.episodes):
        terminated = truncated = False
        ret = 0.0
        info: dict = {}
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            ret += float(r)
        returns.append(ret)
        successes.append(bool(info.get("hurdle_episode_success", False)))
        obs, _ = env.reset()

    env.close()
    print(f"Mean return:    {float(np.mean(returns)):.3f}")
    print(f"Std return:     {float(np.std(returns)):.3f}")
    print(f"Success rate:   {float(np.mean(successes)):.3%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
