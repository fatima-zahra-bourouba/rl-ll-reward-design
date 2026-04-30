#!/usr/bin/env python3
"""
Train a policy on HurdleHumanoidEnv with Stable-Baselines3.

Supported modes (--algo):
  ppo / a2c / sac / td3   — standard SB3 with optional ManualPhasedReward
  eureka                  — PPO + paper-accurate EurekaRewardGenerator
                            (K=4 parallel candidates, zero-shot first iteration,
                             50k-step short training per candidate)
  deepmimic               — PPO + DeepMimicImitationReward (requires --reference-motion)

Eureka API key
──────────────
Set one of these environment variables (or pass --llm-api-key):
  GEMINI_API_KEY   ← recommended (free tier at aistudio.google.com)
  OPENAI_API_KEY
  GROQ_API_KEY

For Gemini, use:
  --llm-gen-base-url https://generativelanguage.googleapis.com/v1beta/openai
  --llm-gen-model    gemini-2.0-flash

For Groq (free):
  --llm-gen-base-url https://api.groq.com/openai/v1
  --llm-gen-model    llama-3.3-70b-versatile

For local Ollama (--local-llm flag):
  Automatically sets base URL to http://localhost:11434/v1

Changes vs previous version
────────────────────────────
  · --seed-reward flag REMOVED (contradicts zero-shot Eureka — see paper §3).
  · EurekaRewardGenerator now generates K=4 candidates per iteration,
    trains each for 50k steps in parallel subprocesses, ranks by fitness.
  · First iteration is true zero-shot: LLM receives only env source code.
  · reward_type string column replaces manual_phased_reward boolean in CSV
    (boolean kept for backwards compat).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FRAMEWORK_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from llm_rl_framework.envs.hurdle_humanoid import HurdleHumanoidEnv
from llm_rl_framework.rewards.manual_phased_reward import ManualPhasedReward
from llm_rl_framework.utils.callbacks import (
    CheckpointWithPathCallback,
    EurekaCallback,
    HurdleDiagnosticsCallback,
)
from llm_rl_framework.utils.llm_reward_tuner import (
    LLMRewardTunerConfig,
    LLMRewardTuningCallback,
)
from llm_rl_framework.utils.results_recorder import (
    append_training_summary_row,
    new_run_dir,
    write_json,
)
from llm_rl_framework.utils.training_algorithms import (
    build_sb3_model,
    list_supported_algorithms,
)


def _parse_timesteps(s: str) -> int:
    return int(s.replace("_", ""))


# ── Environment factories ──────────────────────────────────────────────────

def _make_env_factory(
    rank: int,
    *,
    seed: int,
    reward_module_factory: Callable | None,
    max_episode_steps: int,
) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        mod = reward_module_factory() if reward_module_factory else None
        env = HurdleHumanoidEnv(reward_module=mod)
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
        env.reset(seed=seed + rank)
        return env
    return _init


def _make_vec_env(
    n_envs: int,
    seed: int,
    reward_module_factory: Callable | None,
    max_episode_steps: int,
    vec: str,
) -> DummyVecEnv | SubprocVecEnv:
    factories = [
        _make_env_factory(i, seed=seed,
                          reward_module_factory=reward_module_factory,
                          max_episode_steps=max_episode_steps)
        for i in range(n_envs)
    ]
    if vec.lower() == "dummy" or n_envs == 1:
        return DummyVecEnv(factories)
    return SubprocVecEnv(factories)


def evaluate_policy(
    model,
    *,
    seed: int,
    reward_module_factory: Callable | None,
    n_episodes: int,
    max_episode_steps: int,
) -> dict:
    mod = reward_module_factory() if reward_module_factory else None
    env = HurdleHumanoidEnv(reward_module=mod)
    env = TimeLimit(env, max_episode_steps=max_episode_steps)

    obs, _ = env.reset(seed=seed + 10_000)
    ep_returns: list[float] = []
    successes: list[bool] = []

    for _ in range(n_episodes):
        terminated = truncated = False
        ep_ret = 0.0
        info: dict = {}
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)
        ep_returns.append(ep_ret)
        successes.append(bool(info.get("hurdle_episode_success", False)))
        obs, _ = env.reset()

    env.close()
    return {
        "eval_mean_return":  float(np.mean(ep_returns)),
        "eval_std_return":   float(np.std(ep_returns)),
        "eval_success_rate": float(np.mean(successes)),
        "eval_n_episodes":   int(n_episodes),
    }


# ── CLI ────────────────────────────────────────────────────────────────────

def main() -> int:
    default_tb = str((_FRAMEWORK_ROOT / "results" / "tensorboard").resolve())

    parser = argparse.ArgumentParser(description="SB3 training on HurdleHumanoid.")
    parser.add_argument(
        "--algo", type=str, default="ppo",
        help=(
            f"One of: {', '.join(list_supported_algorithms())}, eureka, deepmimic."
        ),
    )
    parser.add_argument("--timesteps", type=_parse_timesteps, default=500_000)
    parser.add_argument("--n-envs",    type=int, default=4)
    parser.add_argument("--vec",       type=str, default="subproc",
                        choices=("subproc", "dummy"))
    parser.add_argument("--seed",      type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--no-manual-reward", action="store_true",
                        help="Use vanilla Humanoid reward instead of ManualPhasedReward.")
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument("--eval-episodes",     type=int, default=20)
    parser.add_argument("--tensorboard-log",   type=str, default=default_tb)
    parser.add_argument("--no-tensorboard",    action="store_true")
    parser.add_argument("--notes", type=str, default="")

    # ── DeepMimic ───────────────────────────────────────────────────────
    parser.add_argument("--reference-motion", type=str, default="",
                        help="DeepMimic reference .npz (required for --algo deepmimic).")

    # ── LLM param tuner (works with any algo) ───────────────────────────
    parser.add_argument("--llm-reward-tune",      action="store_true")
    parser.add_argument("--llm-tune-every-steps", type=_parse_timesteps, default=50_000)
    parser.add_argument("--llm-window-steps",     type=_parse_timesteps, default=10_000)
    parser.add_argument("--llm-model",            type=str, default="gpt-4o-mini")
    parser.add_argument("--llm-base-url",         type=str,
                        default="https://api.openai.com/v1/chat/completions")

    # ── Eureka ──────────────────────────────────────────────────────────
    # NOTE: --seed-reward is intentionally removed.
    #   True zero-shot Eureka (Ma et al. 2023) generates reward functions
    #   from raw env source code, not from a hand-crafted baseline.
    parser.add_argument("--llm-api-key",      type=str, default="",
                        help="API key (or set GEMINI_API_KEY / OPENAI_API_KEY env var).")
    parser.add_argument("--llm-gen-base-url", type=str,
                        default="https://generativelanguage.googleapis.com/v1beta/openai",
                        help="OpenAI-compatible base URL for Eureka generation.")
    parser.add_argument("--llm-gen-model",    type=str, default="gemini-2.0-flash",
                        help="Model name for Eureka reward generation.")
    parser.add_argument("--generate-every",   type=_parse_timesteps, default=150_000,
                        help="Trigger a new Eureka iteration every N env steps.")
    parser.add_argument("--eval-candidate-episodes", type=int, default=20,
                        help="Deterministic episodes to evaluate each candidate.")
    parser.add_argument("--local-llm",        action="store_true",
                        help="Use local Ollama at http://localhost:11434/v1.")

    args = parser.parse_args()
    algo = args.algo.lower().strip()

    # ── Resolve API key from env vars if not passed explicitly ──────────
    if not args.llm_api_key:
        args.llm_api_key = (
            os.environ.get("GEMINI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GROQ_API_KEY")
            or ""
        )

    # ── Local LLM convenience shortcut ──────────────────────────────────
    if args.local_llm:
        args.llm_gen_base_url = "http://localhost:11434/v1"
        args.llm_api_key = args.llm_api_key or "ollama"
        if args.llm_gen_model == "gemini-2.0-flash":
            args.llm_gen_model = "qwen2.5-coder:14b"
        print(f"[LLM] Local Ollama: {args.llm_gen_model} @ {args.llm_gen_base_url}")

    tb_log = None if args.no_tensorboard else args.tensorboard_log
    started = time.perf_counter()

    # Descriptive run directory: algo + key hyperparams, no raw timestamp.
    # Examples:
    #   eureka_seed0_k4_150ktrigger_gemini
    #   ppo_manual_seed0
    #   deepmimic_seed0
    if algo == "eureka":
        model_tag = args.llm_gen_model.split("-")[0]   # e.g. "gemini", "llama"
        run_label = (
            f"eureka"
            f"_seed{args.seed}"
            f"_k4"
            f"_{args.generate_every // 1000}ktrigger"
            f"_{model_tag}"
        )
    elif algo == "deepmimic":
        run_label = f"deepmimic_seed{args.seed}"
    elif not args.no_manual_reward and algo not in ("eureka", "deepmimic"):
        run_label = f"{algo}_manual_seed{args.seed}"
    else:
        run_label = f"{algo}_vanilla_seed{args.seed}"

    # Build run_dir using the descriptive label. If new_run_dir doesn't
    # accept a suffix kwarg (older results_recorder), we create it manually.
    results_root = _FRAMEWORK_ROOT / "results" / "runs"
    results_root.mkdir(parents=True, exist_ok=True)
    run_dir = results_root / run_label
    # Avoid collisions if the same label is re-used
    if run_dir.exists():
        run_dir = results_root / f"{run_label}_2"
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── Build reward module factory ──────────────────────────────────────

    if algo == "deepmimic":
        if not args.reference_motion:
            raise SystemExit(
                "--reference-motion is required for --algo deepmimic."
            )
        from llm_rl_framework.rewards.deepmimic_imitation_reward import (
            DeepMimicImitationReward,
            load_reference_motion,
        )
        ref = load_reference_motion(args.reference_motion)
        reward_module_factory: Callable | None = lambda: DeepMimicImitationReward(ref)
        reward_type = "deepmimic"
        manual_reward = True

    elif algo == "eureka":
        # Eureka starts with NO reward module — vanilla humanoid reward is
        # used until the first candidate is promoted (typically after
        # generate_every steps, usually 150k).
        reward_module_factory = None
        reward_type = "eureka"
        manual_reward = False

    elif not args.no_manual_reward:
        reward_module_factory = lambda: ManualPhasedReward()
        reward_type = "manual_phased"
        manual_reward = True

    else:
        reward_module_factory = None
        reward_type = "vanilla"
        manual_reward = False

    # ── Build training VecEnv ────────────────────────────────────────────

    train_env = _make_vec_env(
        n_envs=args.n_envs,
        seed=args.seed,
        reward_module_factory=reward_module_factory,
        max_episode_steps=args.max_episode_steps,
        vec=args.vec,
    )

    # ── Build SB3 model ──────────────────────────────────────────────────

    model = build_sb3_model(
        "ppo" if algo == "eureka" else algo,
        train_env,
        tensorboard_log=tb_log,
        seed=args.seed,
        learning_rate=args.learning_rate,
        verbose=1,
    )

    # ── Build callbacks ──────────────────────────────────────────────────

    callbacks = []
    callbacks.append(HurdleDiagnosticsCallback(log_every=2048))

    callbacks.append(LLMRewardTuningCallback(
        LLMRewardTunerConfig(
            enabled=bool(args.llm_reward_tune),
            tune_every_steps=int(args.llm_tune_every_steps),
            window_steps=int(args.llm_window_steps),
            model=str(args.llm_model),
            base_url=str(args.llm_base_url),
        )
    ))

    if algo == "eureka":
        if not args.llm_api_key:
            print(
                "[Eureka] WARNING: No API key found.\n"
                "  Set GEMINI_API_KEY (recommended, free) or OPENAI_API_KEY, "
                "or pass --llm-api-key.\n"
                "  Get a free Gemini key at: https://aistudio.google.com"
            )

        # Save an initial checkpoint so the generator has something to
        # warm-start candidate training from on the very first iteration.
        initial_ckpt = str(run_dir / "model_checkpoint_0_steps")
        model.save(initial_ckpt)
        print(f"[Eureka] Saved initial checkpoint → {initial_ckpt}.zip")

        # CheckpointWithPathCallback must run BEFORE EurekaCallback so the
        # generator's model path is updated before each generation cycle.
        checkpoint_cb = CheckpointWithPathCallback(
            save_freq=max(1, args.generate_every // (args.n_envs * 2)),
            save_path=str(run_dir),
            name_prefix="model_checkpoint",
            generator=None,   # wired below after generator is created
            verbose=1,
        )

        # Read info_keys from a temporary env instance
        _tmp = HurdleHumanoidEnv()
        _info_keys = _tmp.info_keys
        _tmp.close()

        from llm_rl_framework.utils.llm_reward_generator import EurekaRewardGenerator
        generator = EurekaRewardGenerator(
            vec_env=train_env,
            model_zip_path=f"{initial_ckpt}.zip",
            run_dir=str(run_dir),
            info_keys=_info_keys,
            api_key=args.llm_api_key or None,
            api_base_url=args.llm_gen_base_url,
            llm_model=args.llm_gen_model,
            generate_every_steps=args.generate_every,
            eval_episodes=args.eval_candidate_episodes,
            stats_window=10_000,
        )

        checkpoint_cb._generator = generator   # wire in now

        eureka_cb = EurekaCallback(generator=generator, stats_window=10_000)
        callbacks.extend([checkpoint_cb, eureka_cb])

        print(
            f"[Eureka] Configuration:\n"
            f"  Model   : {args.llm_gen_model}\n"
            f"  Base URL: {args.llm_gen_base_url}\n"
            f"  K       : 4 candidates per iteration\n"
            f"  Budget  : 50 000 steps per candidate\n"
            f"  Trigger : every {args.generate_every:,} main-loop steps\n"
            f"  Eval    : {args.eval_candidate_episodes} episodes per candidate\n"
        )

    # ── Train ────────────────────────────────────────────────────────────

    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        tb_log_name=f"{algo}_hurdle_seed{args.seed}",
    )

    training_seconds = time.perf_counter() - started

    # ── Final evaluation ─────────────────────────────────────────────────

    # For Eureka, evaluate with the best promoted candidate (if any)
    final_reward_factory = reward_module_factory
    if algo == "eureka" and generator._best_fn_path is not None:
        from llm_rl_framework.rewards.eureka_reward import EurekaReward
        best_path = str(generator._best_fn_path)
        final_reward_factory = lambda: EurekaReward(best_path)

    eval_metrics = evaluate_policy(
        model,
        seed=args.seed,
        reward_module_factory=final_reward_factory,
        n_episodes=args.eval_episodes,
        max_episode_steps=args.max_episode_steps,
    )

    model.save(str(run_dir / "model.zip"))
    train_env.close()

    # ── Save results ─────────────────────────────────────────────────────

    ts_utc = datetime.now(timezone.utc).isoformat()
    config_payload = {
        "algorithm": algo,
        "total_timesteps": args.timesteps,
        "seed": args.seed,
        "n_envs": args.n_envs,
        "vec": args.vec,
        "reward_type": reward_type,
        "manual_phased_reward": manual_reward,
        "learning_rate": args.learning_rate,
        "max_episode_steps": args.max_episode_steps,
        "eval_episodes": args.eval_episodes,
        "tensorboard_log": tb_log,
        "notes": args.notes,
        # Eureka-specific
        **({"eureka_llm_model": args.llm_gen_model,
            "eureka_generate_every": args.generate_every,
            "eureka_k_candidates": 4,
            "eureka_short_train_steps": 50_000,
            "eureka_best_return": float(generator._best_return)
                if algo == "eureka" else None,
            "eureka_iterations": generator._iteration
                if algo == "eureka" else None,
            } if algo == "eureka" else {}),
    }
    metrics_payload = {
        **eval_metrics,
        "training_wall_time_sec": float(training_seconds),
        "finished_at_utc": ts_utc,
    }

    write_json(run_dir / "config.json", config_payload)
    write_json(run_dir / "metrics.json", metrics_payload)

    summary_row = {
        "timestamp_utc":        ts_utc,
        "run_dir":              str(run_dir.resolve()),
        "algorithm":            algo,
        "total_timesteps":      args.timesteps,
        "seed":                 args.seed,
        "n_envs":               args.n_envs,
        "reward_type":          reward_type,
        "manual_phased_reward": manual_reward,
        "learning_rate":        args.learning_rate,
        "eval_mean_return":     eval_metrics["eval_mean_return"],
        "eval_std_return":      eval_metrics["eval_std_return"],
        "eval_success_rate":    eval_metrics["eval_success_rate"],
        "eval_n_episodes":      eval_metrics["eval_n_episodes"],
        "notes":                args.notes,
    }
    csv_path = append_training_summary_row(summary_row)

    print("\n═══ Run complete ═══")
    print(f"Run directory  : {run_dir}")
    print(f"Summary CSV    : {csv_path}")
    print(f"Reward type    : {reward_type}")
    print(f"Mean return    : {eval_metrics['eval_mean_return']:.3f}")
    print(f"Success rate   : {eval_metrics['eval_success_rate']:.3%}")
    if algo == "eureka":
        print(f"Eureka iters   : {generator._iteration}")
        print(f"Best return    : {generator._best_return:.3f}")
        print(f"History        : {run_dir / 'eureka_history.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())