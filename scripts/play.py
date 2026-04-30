#!/usr/bin/env python3
"""
Watch the hurdle Humanoid in MuJoCo.

- With ``--model``: load a trained SB3 checkpoint and act greedily.
- With ``--random``: sample random actions (no training needed — useful to check rendering).

Run from repo root (``e:\\SOAI``)::

    python llm_rl_framework/scripts/play.py --random --episodes 2
    python llm_rl_framework/scripts/play.py path/to/model.zip --algo ppo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FRAMEWORK_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gymnasium.wrappers import TimeLimit
from stable_baselines3 import A2C, PPO, SAC, TD3

from llm_rl_framework.envs.hurdle_humanoid import HurdleHumanoidEnv
from llm_rl_framework.rewards.manual_phased_reward import ManualPhasedReward


def _load(path: Path, algo: str):
    loaders = {"ppo": PPO, "a2c": A2C, "sac": SAC, "td3": TD3}
    return loaders[algo.lower()].load(str(path))


def main() -> int:
    p = argparse.ArgumentParser(description="Render HurdleHumanoid (trained or random).")
    p.add_argument(
        "model_path",
        nargs="?",
        default=None,
        type=Path,
        help="Path to model.zip (omit with --random)",
    )
    p.add_argument("--algo", type=str, default="ppo", choices=("ppo", "a2c", "sac", "td3"))
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument(
        "--max-episode-steps",
        type=int,
        default=1000,
        help="Cap episode length (lower = shorter demo).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--random",
        action="store_true",
        help="Ignore model; random actions (sanity check for MuJoCo window).",
    )
    p.add_argument(
        "--no-manual-reward",
        action="store_true",
        help="Use vanilla Humanoid reward in the env.",
    )
    args = p.parse_args()

    if not args.random and args.model_path is None:
        p.error("Provide model.zip or use --random")

    reward_mod = None if args.no_manual_reward else ManualPhasedReward()
    env = HurdleHumanoidEnv(reward_module=reward_mod, render_mode="human")
    env = TimeLimit(env, max_episode_steps=args.max_episode_steps)

    model = None if args.random else _load(args.model_path, args.algo)

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        terminated = truncated = False
        while not (terminated or truncated):
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _reward, terminated, truncated, _info = env.step(action)

    env.close()
    print("Done. Close this terminal if the window already closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
