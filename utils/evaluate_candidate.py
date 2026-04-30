#!/usr/bin/env python3
"""
evaluate_candidate.py  (paper-accurate rewrite)
================================================
Evaluates a single LLM-generated reward candidate by:
  1. Loading the candidate as an EurekaReward module.
  2. Running a SHORT PPO training run (--train-steps, default 50 000) from
     the provided model checkpoint using the candidate reward.
  3. Running --episodes deterministic evaluation episodes.
  4. Printing a single JSON line to stdout.

This is the ONLY place LLM-generated code executes — completely isolated
from the main training process via subprocess.

Paper accuracy notes
────────────────────
The Eureka paper trains each candidate from a SHARED initialisation (the
current champion checkpoint) for a short budget, then ranks by fitness.
This is what --train-steps implements here.

If --train-steps 0 is passed, the script falls back to pure rollout
evaluation (the old behaviour), useful for quick smoke-tests.

Output (always JSON to stdout):
    {"mean_return": 142.3, "std_return": 28.1, "success_rate": 0.4,
     "n_episodes": 20, "train_steps_done": 50000, "error": false}

Usage:
    python scripts/evaluate_candidate.py \\
        --candidate path/to/candidate_0001.py \\
        --model     path/to/model_checkpoint_150000_steps.zip \\
        --episodes  20 \\
        --train-steps 50000 \\
        --seed      0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FRAMEWORK_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _fail(msg: str, train_steps_done: int = 0) -> None:
    """Print a JSON error result to stdout so the parent process can parse it."""
    print(json.dumps({
        "mean_return":      -1e9,
        "std_return":       0.0,
        "success_rate":     0.0,
        "n_episodes":       0,
        "train_steps_done": train_steps_done,
        "error":            True,
        "error_msg":        msg,
    }))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Short-train then evaluate an Eureka reward candidate."
    )
    parser.add_argument("--candidate",   required=True,
                        help="Path to the candidate .py file.")
    parser.add_argument("--model",       required=True,
                        help="Path to model.zip checkpoint (warm-start).")
    parser.add_argument("--episodes",    type=int, default=20,
                        help="Deterministic evaluation episodes after training.")
    parser.add_argument("--train-steps", type=int, default=50_000,
                        help="Short PPO training steps with candidate reward. "
                             "Set 0 to skip training (rollout-only mode).")
    parser.add_argument("--algo",        type=str, default="ppo",
                        choices=("ppo", "a2c", "sac", "td3"),
                        help="Algorithm used to train the checkpoint.")
    parser.add_argument("--n-envs",      type=int, default=4,
                        help="Parallel envs for the short training run.")
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument("--seed",        type=int, default=0)
    args = parser.parse_args()

    # ── Imports ───────────────────────────────────────────────────────────
    try:
        from gymnasium.wrappers import TimeLimit
        from stable_baselines3 import PPO, A2C, SAC, TD3
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

        from llm_rl_framework.envs.hurdle_humanoid import HurdleHumanoidEnv
        from llm_rl_framework.rewards.eureka_reward import EurekaReward
    except ImportError as e:
        _fail(f"Import error: {e}")
        return 1

    loaders = {"ppo": PPO, "a2c": A2C, "sac": SAC, "td3": TD3}

    # ── Load reward candidate ─────────────────────────────────────────────
    try:
        reward_module = EurekaReward(args.candidate)
    except Exception as e:
        _fail(f"Failed to load candidate '{args.candidate}': {e}")
        return 1

    # ── Short training run ────────────────────────────────────────────────
    train_steps_done = 0

    if args.train_steps > 0:
        # Build a small VecEnv for the short training run
        def _make_env(rank: int):
            def _init():
                mod = EurekaReward(args.candidate)
                env = HurdleHumanoidEnv(reward_module=mod)
                env = TimeLimit(env, max_episode_steps=args.max_episode_steps)
                env.reset(seed=args.seed + rank)
                return env
            return _init

        n_envs = min(args.n_envs, 4)   # cap at 4 regardless of arg
        factories = [_make_env(i) for i in range(n_envs)]

        try:
            # SubprocVecEnv is faster but can cause issues inside a subprocess;
            # DummyVecEnv is safer here.
            train_vec = DummyVecEnv(factories)
        except Exception as e:
            _fail(f"Could not build training VecEnv: {e}")
            return 1

        try:
            # Warm-start from the champion checkpoint
            model = loaders[args.algo].load(
                args.model,
                env=train_vec,
                device="cpu",   # subprocesses share GPU → use CPU to avoid conflicts
            )
        except Exception as e:
            _fail(f"Failed to load model '{args.model}': {e}")
            train_vec.close()
            return 1

        try:
            model.learn(
                total_timesteps=args.train_steps,
                reset_num_timesteps=False,   # continue numbering from checkpoint
                progress_bar=False,
            )
            train_steps_done = args.train_steps
        except Exception as e:
            _fail(f"Short training crashed: {e}", train_steps_done)
            train_vec.close()
            return 1

        train_vec.close()

    else:
        # Rollout-only mode — load model without training
        try:
            _env_single = HurdleHumanoidEnv(reward_module=reward_module)
            _env_single = TimeLimit(_env_single,
                                    max_episode_steps=args.max_episode_steps)
            model = loaders[args.algo].load(args.model, env=_env_single, device="cpu")
            _env_single.close()
        except Exception as e:
            _fail(f"Failed to load model for rollout: {e}")
            return 1

    # ── Deterministic evaluation ──────────────────────────────────────────
    try:
        eval_mod = EurekaReward(args.candidate)
        eval_env = HurdleHumanoidEnv(reward_module=eval_mod)
        eval_env = TimeLimit(eval_env, max_episode_steps=args.max_episode_steps)
    except Exception as e:
        _fail(f"Could not build eval env: {e}", train_steps_done)
        return 1

    ep_returns: list[float] = []
    ep_successes: list[float] = []

    try:
        obs, _ = eval_env.reset(seed=args.seed + 99_999)

        for _ in range(args.episodes):
            terminated = truncated = False
            ep_return = 0.0
            last_info: dict = {}

            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, last_info = eval_env.step(action)
                ep_return += float(reward)

            ep_returns.append(ep_return)
            ep_successes.append(
                float(bool(last_info.get("hurdle_episode_success", False)))
            )
            obs, _ = eval_env.reset()

    except Exception as e:
        _fail(f"Evaluation crashed: {e}", train_steps_done)
        return 1
    finally:
        eval_env.close()

    # ── Output ────────────────────────────────────────────────────────────
    result = {
        "mean_return":      float(np.mean(ep_returns)),
        "std_return":       float(np.std(ep_returns)),
        "success_rate":     float(np.mean(ep_successes)),
        "n_episodes":       args.episodes,
        "train_steps_done": train_steps_done,
        "error":            False,
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())