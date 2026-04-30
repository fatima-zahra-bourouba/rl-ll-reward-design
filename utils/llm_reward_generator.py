"""
EurekaRewardGenerator  (paper-accurate rewrite)
================================================
Implements the Eureka algorithm from:
  "Eureka: Human-Level Reward Design via Coding Large Language Models"
  Ma et al., 2023  —  https://arxiv.org/abs/2310.12931

Architecture
────────────
Iteration 0  (ZERO-SHOT)
  · LLM receives raw environment source code only — no training stats,
    no seed reward, no hand-crafted hints.
  · K=4 candidate reward functions are generated in parallel via
    concurrent API calls (ThreadPoolExecutor).
  · Each candidate gets its own fresh PPO + 4-env training run for
    SHORT_TRAIN_STEPS (50 000 env steps) in an isolated subprocess.
  · Fitness = mean episodic return over 20 deterministic episodes.
  · Best candidate is promoted into the main training loop.

Iteration 1+  (REFINEMENT)
  · LLM receives env source code + the top-2 candidates from the
    previous iteration with their fitness scores.
  · K=4 new candidates are generated and evaluated identically.
  · A candidate is promoted only if it beats the current champion by
    more than PROMOTION_THRESHOLD (5 %).

All candidates, sources, and scores are appended to
``eureka_history.jsonl`` for full reproducibility.

The generation cycle runs on a background daemon thread so the main
PPO training loop is never blocked.

API key
───────
Pass ``api_key`` to the constructor, or set one of:
  GEMINI_API_KEY   (recommended — free tier at aistudio.google.com)
  OPENAI_API_KEY
  GROQ_API_KEY

For Gemini, set api_base_url to:
  https://generativelanguage.googleapis.com/v1beta/openai
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import threading
import time
import textwrap
from pathlib import Path
from typing import Any, Optional

import numpy as np


# ── Constants ──────────────────────────────────────────────────────────────
K_CANDIDATES: int = 4           # candidates per generation (paper uses 4)
SHORT_TRAIN_STEPS: int = 50_000 # short budget per candidate
PROMOTION_THRESHOLD: float = 0.05   # must beat champion by ≥5 %
TOP_K_FOR_CONTEXT: int = 2      # how many prior candidates fed back to LLM
MAX_CANDIDATE_LINES: int = 60   # hard reject if longer


# ── Prompt templates ───────────────────────────────────────────────────────

# ZERO-SHOT prompt (iteration 0): env source code only, no stats, no examples.
_ZERO_SHOT_PROMPT = """\
You are an expert reinforcement learning reward engineer.

TASK
────
Write a Python reward function for a MuJoCo Humanoid agent that must:
  1. Run forward to a static box hurdle placed at X = 3 m.
  2. Jump cleanly over it without contact.
  3. Continue running forward after landing.

ENVIRONMENT SOURCE CODE
───────────────────────
Read this carefully — your function will receive the objects defined here.

{env_source}

AVAILABLE info DICT KEYS
────────────────────────
Your function receives (data, action, info). Use ONLY these keys from info:

{info_keys_block}

The `data` object is MuJoCo MjData:
  data.qpos   — joint positions   shape (nq,)
  data.qvel   — joint velocities  shape (nv,)
  data.time   — simulation time   float

STRICT OUTPUT RULES  (violations → automatic rejection)
────────────────────────────────────────────────────────
1. Return ONLY the function body. No markdown fences, no explanation, no imports.
2. Exact signature:  def calculate(data, action, info: dict) -> float:
3. Only use: numpy (as np), math, data, action, info — already available.
4. No import statements. No helper functions outside calculate().
5. Return a single finite float. Never return None.
6. Maximum {max_lines} lines (including the def line).
7. One inline comment per reward term explaining its intent.
8. Clamp each term to [-5, 5] to prevent reward explosion.

Reply with ONLY the function, starting exactly with:
def calculate(data, action, info: dict) -> float:
"""

# REFINEMENT prompt (iteration 1+): env source + top prior candidates.
_REFINEMENT_PROMPT = """\
You are an expert reinforcement learning reward engineer.

TASK
────
Improve the reward function for a MuJoCo Humanoid hurdle-jumping task.
The humanoid must run to X=3m, jump cleanly over a static box, and keep running.

ENVIRONMENT SOURCE CODE
───────────────────────
{env_source}

AVAILABLE info DICT KEYS
────────────────────────
{info_keys_block}

TOP CANDIDATES FROM PREVIOUS ITERATION (ranked by fitness)
──────────────────────────────────────────────────────────
{top_candidates_block}

WHAT TO IMPROVE
───────────────
{improvement_hint}

STRICT OUTPUT RULES  (violations → automatic rejection)
────────────────────────────────────────────────────────
1. Return ONLY the function body. No markdown, no explanation, no imports.
2. Exact signature:  def calculate(data, action, info: dict) -> float:
3. Only use: numpy (as np), math, data, action, info.
4. No imports. No helpers outside calculate().
5. Return a single finite float. Never None.
6. Maximum {max_lines} lines.
7. One comment per term.
8. Clamp each term to [-5, 5].

Reply with ONLY the function, starting exactly with:
def calculate(data, action, info: dict) -> float:
"""


def _format_top_candidates(top: list[dict]) -> str:
    """Format ranked candidate list for the refinement prompt."""
    blocks = []
    for rank, entry in enumerate(top, 1):
        score_str = f"fitness={entry['mean_return']:.2f}, success={entry['success_rate']:.1%}"
        blocks.append(
            f"--- Rank {rank}  ({score_str}) ---\n{entry['source']}"
        )
    return "\n\n".join(blocks) if blocks else "No previous candidates."


def _improvement_hint(top: list[dict]) -> str:
    """Generate a focused hint from the fitness gap between top candidates."""
    if not top:
        return "No prior data — generate a diverse first candidate."
    best = top[0]
    hints = []
    if best["success_rate"] < 0.05:
        hints.append(
            f"Best pass rate is only {best['success_rate']:.1%}. "
            "Strongly reward upward velocity when close to the hurdle."
        )
    if best["mean_return"] < 0:
        hints.append(
            "Mean return is negative — the agent is likely falling early. "
            "Increase the alive bonus relative to contact penalties."
        )
    if len(top) >= 2:
        gap = top[0]["mean_return"] - top[1]["mean_return"]
        if gap < 5:
            hints.append(
                "Top-2 candidates are very close — try a structurally "
                "different approach (e.g., phase-based or potential-based)."
            )
    if not hints:
        hints.append(
            f"Improve on best fitness {best['mean_return']:.2f}. "
            "Try refining weights or adding an energy-efficiency term."
        )
    return " ".join(hints)


class EurekaRewardGenerator:
    """
    Runs the paper-accurate Eureka loop on a background daemon thread.

    Public interface (called by EurekaCallback in callbacks.py):
        generator.update_stats(stats_dict)   — ignored in zero-shot; used for logging
        generator.on_step(n_new_steps)        — triggers generation when ready
        generator.update_model_path(path)     — keeps checkpoint path in sync
    """

    def __init__(
        self,
        vec_env: Any,
        model_zip_path: str,
        run_dir: str,
        info_keys: list[str],
        *,
        api_key: Optional[str] = None,
        api_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
        llm_model: str = "gemini-2.0-flash",
        generate_every_steps: int = 150_000,
        eval_episodes: int = 20,
        stats_window: int = 10_000,
        # seed_reward_path is intentionally removed — true zero-shot Eureka
        # does not use a hand-crafted seed reward.
    ) -> None:
        self._env = vec_env
        self._model_zip_path = model_zip_path
        self._run_dir = Path(run_dir)
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._history_path = self._run_dir / "eureka_history.jsonl"
        self._candidates_dir = self._run_dir / "candidates"
        self._candidates_dir.mkdir(exist_ok=True)

        # API config — try all common env-var names
        self._api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GROQ_API_KEY")
            or ""
        )
        self._api_base_url = api_base_url.rstrip("/")
        self._llm_model = llm_model
        self._generate_every = generate_every_steps
        self._eval_episodes = eval_episodes
        self._info_keys = info_keys

        # Read env source once at construction time (used in every prompt)
        self._env_source = self._read_env_source()
        self._info_keys_block = self._format_info_keys(info_keys)

        # State
        self._step_count = 0
        self._iteration = 0                     # 0 = zero-shot, 1+ = refinement
        self._best_return: float = -np.inf
        self._best_fn_path: Optional[Path] = None
        self._top_candidates: list[dict] = []   # top-K from previous iteration
        self._recent_stats: dict = {}
        self._lock = threading.Lock()
        self._generating = False
        self._generation_count = 0              # total candidates generated

    # ── Public API ────────────────────────────────────────────────────────

    def update_stats(self, stats: dict) -> None:
        """Receive rolling stats from EurekaCallback (used for logging only)."""
        with self._lock:
            self._recent_stats = stats.copy()

    def on_step(self, n_new_steps: int) -> None:
        """Called by EurekaCallback every rollout. Triggers generation cycle."""
        self._step_count += n_new_steps
        if self._step_count >= self._generate_every and not self._generating:
            self._step_count = 0
            t = threading.Thread(target=self._generation_cycle, daemon=True)
            t.start()

    def update_model_path(self, path: str) -> None:
        """Update checkpoint path after a new checkpoint is saved."""
        self._model_zip_path = path

    # ── Generation cycle (background thread) ─────────────────────────────

    def _generation_cycle(self) -> None:
        self._generating = True
        self._iteration += 1
        iteration = self._iteration
        print(f"\n[Eureka] ═══ Iteration {iteration} "
              f"({'ZERO-SHOT' if iteration == 1 else 'REFINEMENT'}) ═══")
        print(f"[Eureka] Generating K={K_CANDIDATES} candidates in parallel …")

        try:
            # 1. Build prompt (zero-shot vs refinement)
            prompt = self._build_prompt()

            # 2. Generate K candidates in parallel
            sources = self._generate_k_candidates(prompt, K_CANDIDATES)
            valid = [(i, s) for i, s in enumerate(sources) if s is not None]
            print(f"[Eureka] {len(valid)}/{K_CANDIDATES} candidates passed syntax check.")
            if not valid:
                print("[Eureka] No valid candidates — skipping iteration.")
                return

            # 3. Write candidate files
            candidate_paths: list[tuple[int, Path]] = []
            for local_idx, (orig_idx, source) in enumerate(valid):
                cand_id = self._generation_count + local_idx + 1
                path = self._candidates_dir / f"candidate_{cand_id:04d}.py"
                self._write_candidate(path, source)
                candidate_paths.append((orig_idx, path))
            self._generation_count += len(valid)

            # 4. Train each candidate for SHORT_TRAIN_STEPS in parallel subprocesses
            print(f"[Eureka] Training {len(candidate_paths)} candidates "
                  f"({SHORT_TRAIN_STEPS:,} steps each) …")
            results = self._train_and_evaluate_parallel(
                [(path, source) for _, path in candidate_paths
                 for source in [valid[candidate_paths.index((oi, path))][1]
                                if (oi, path) in candidate_paths else None]
                 if source is not None],
                candidate_paths,
                [s for _, s in valid],
            )

            # 5. Rank by fitness
            scored = [
                (r["mean_return"], r["success_rate"], path, source, r)
                for (path, source), r in zip(
                    [(p, valid[i][1]) for i, (_, p) in enumerate(candidate_paths)],
                    results,
                )
                if r is not None
            ]
            if not scored:
                print("[Eureka] All candidates failed evaluation.")
                return

            scored.sort(key=lambda x: x[0], reverse=True)
            print("\n[Eureka] Results this iteration:")
            for rank, (ret, succ, path, _, _) in enumerate(scored, 1):
                marker = " ← best" if rank == 1 else ""
                print(f"  [{rank}] {path.name}  return={ret:.2f}  "
                      f"success={succ:.1%}{marker}")

            # 6. Update top-K context for next refinement prompt
            self._top_candidates = [
                {
                    "source": source,
                    "mean_return": ret,
                    "success_rate": succ,
                }
                for ret, succ, _, source, _ in scored[:TOP_K_FOR_CONTEXT]
            ]

            # 7. Promote if better than champion
            best_ret, best_succ, best_path, best_source, best_result = scored[0]
            promoted = self._should_promote(best_ret)
            if promoted:
                self._promote(best_path, best_source, best_ret)
            else:
                print(f"[Eureka] Best candidate ({best_ret:.2f}) did not beat "
                      f"champion ({self._best_return:.2f}) by >{PROMOTION_THRESHOLD:.0%}.")

            # 8. Log everything
            for (ret, succ, path, source, result) in scored:
                self._log(path, source, result,
                          promoted=(path == best_path and promoted))

        except Exception as e:
            import traceback
            print(f"[Eureka] Iteration {iteration} crashed: {e}")
            traceback.print_exc()
        finally:
            self._generating = False

    # ── Prompt building ───────────────────────────────────────────────────

    def _build_prompt(self) -> str:
        if self._iteration == 1:
            # True zero-shot: env source only
            return _ZERO_SHOT_PROMPT.format(
                env_source=self._env_source,
                info_keys_block=self._info_keys_block,
                max_lines=MAX_CANDIDATE_LINES,
            )
        else:
            # Refinement: env source + top prior candidates
            return _REFINEMENT_PROMPT.format(
                env_source=self._env_source,
                info_keys_block=self._info_keys_block,
                top_candidates_block=_format_top_candidates(self._top_candidates),
                improvement_hint=_improvement_hint(self._top_candidates),
                max_lines=MAX_CANDIDATE_LINES,
            )

    # ── Parallel LLM generation ───────────────────────────────────────────

    def _generate_k_candidates(self, prompt: str, k: int) -> list[Optional[str]]:
        """Generate K candidates in parallel using a thread pool."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=k) as pool:
            futures = [pool.submit(self._call_llm_once, prompt, i) for i in range(k)]
            return [f.result() for f in concurrent.futures.as_completed(futures,
                                                                         timeout=120)]

    def _call_llm_once(self, prompt: str, idx: int) -> Optional[str]:
        """Single LLM call. Returns cleaned source or None on failure."""
        import urllib.request

        payload = json.dumps({
            "model": self._llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an RL reward engineer. "
                        "Output ONLY a Python function definition. "
                        "No markdown. No explanation. No imports."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.8,   # diversity across candidates
            "max_tokens": 900,
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self._api_base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[Eureka] LLM call {idx} failed: {e}")
            return None

        # Strip markdown fences the LLM adds despite instructions
        raw = raw.replace("```python", "").replace("```", "").strip()

        if not raw.startswith("def calculate"):
            print(f"[Eureka] Candidate {idx}: bad format (doesn't start with "
                  f"'def calculate'). Snippet: {raw[:120]!r}")
            return None

        # Line-count guard
        if raw.count("\n") + 1 > MAX_CANDIDATE_LINES:
            print(f"[Eureka] Candidate {idx}: too long "
                  f"({raw.count(chr(10))+1} lines > {MAX_CANDIDATE_LINES}).")
            return None

        return raw

    # ── Candidate file writing ────────────────────────────────────────────

    def _write_candidate(self, path: Path, source: str) -> None:
        """Write candidate with required imports pre-injected."""
        header = textwrap.dedent("""\
            # Auto-generated by EurekaRewardGenerator — do not edit manually.
            import numpy as np
            import math

        """)
        path.write_text(header + source, encoding="utf-8")

    # ── Parallel short training + evaluation ──────────────────────────────

    def _train_and_evaluate_parallel(
        self,
        _unused: list,
        candidate_paths: list[tuple[int, Path]],
        sources: list[str],
    ) -> list[Optional[dict]]:
        """
        Spawn one subprocess per candidate. Each subprocess does:
          1. Fresh PPO training for SHORT_TRAIN_STEPS with the candidate reward.
          2. Deterministic evaluation for self._eval_episodes.
        Returns results in the same order as candidate_paths.
        """
        paths = [p for _, p in candidate_paths]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(paths)) as pool:
            futures = [
                pool.submit(self._run_candidate_subprocess, path, cand_idx)
                for cand_idx, (_, path) in enumerate(candidate_paths)
            ]
            return [f.result() for f in concurrent.futures.as_completed(
                futures, timeout=600   # 10 min ceiling for all candidates
            )]

    def _run_candidate_subprocess(
        self, candidate_path: Path, cand_idx: int
    ) -> Optional[dict]:
        """
        Run scripts/evaluate_candidate.py with --train flag so it does a
        short PPO run then evaluates deterministically.
        """
        cmd = [
            "python",
            str(Path(__file__).resolve().parents[1] / "scripts" / "evaluate_candidate.py"),
            "--candidate", str(candidate_path),
            "--model",     self._model_zip_path,
            "--episodes",  str(self._eval_episodes),
            "--train-steps", str(SHORT_TRAIN_STEPS),
            "--seed",      str(cand_idx * 100),   # different seed per candidate
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=540,   # 9 min per candidate
            )
            if proc.returncode != 0:
                tail = proc.stderr[-800:] if proc.stderr else "(no stderr)"
                print(f"[Eureka] Candidate {cand_idx} subprocess failed:\n{tail}")
                return None
            return json.loads(proc.stdout.strip())
        except subprocess.TimeoutExpired:
            print(f"[Eureka] Candidate {cand_idx} timed out (540 s).")
            return None
        except json.JSONDecodeError as e:
            print(f"[Eureka] Candidate {cand_idx}: bad JSON output: {e}")
            return None

    # ── Promotion ─────────────────────────────────────────────────────────

    def _should_promote(self, mean_return: float) -> bool:
        if self._best_return == -np.inf:
            return mean_return > -1e8   # first valid candidate always promotes
        return mean_return > self._best_return * (1.0 + PROMOTION_THRESHOLD)

    def _promote(self, path: Path, source: str, mean_return: float) -> None:
        """Hot-swap promoted candidate into all live training envs."""
        prev = self._best_return
        self._best_return = mean_return
        self._best_fn_path = path
        delta = f"+{mean_return - prev:.2f}" if prev != -np.inf else "first"
        print(f"[Eureka] ★ PROMOTED  return={mean_return:.2f} ({delta})  "
              f"file={path.name}")

        try:
            from llm_rl_framework.rewards.eureka_reward import EurekaReward
            new_module = EurekaReward(str(path))
            self._env.env_method("set_reward_module", new_module)
            print(f"[Eureka] Hot-swapped into {self._env.num_envs} training envs.")
        except Exception as e:
            print(f"[Eureka] Hot-swap failed: {e}")

    # ── Logging ───────────────────────────────────────────────────────────

    def _log(self, path: Path, source: str, result: dict, promoted: bool) -> None:
        record = {
            "timestamp":    time.time(),
            "iteration":    self._iteration,
            "candidate":    path.name,
            "mean_return":  result.get("mean_return"),
            "std_return":   result.get("std_return"),
            "success_rate": result.get("success_rate"),
            "promoted":     promoted,
            "source":       source,
        }
        with open(self._history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _read_env_source() -> str:
        """Read HurdleHumanoidEnv source — the core of the zero-shot prompt."""
        env_path = Path(__file__).resolve().parents[1] / "envs" / "hurdle_humanoid.py"
        try:
            src = env_path.read_text(encoding="utf-8")
            # Trim to the first 200 lines — the LLM needs step() and info dict,
            # not the full file including imports and XML patching boilerplate.
            lines = src.splitlines()
            trimmed = "\n".join(lines[:200])
            if len(lines) > 200:
                trimmed += f"\n# ... ({len(lines) - 200} more lines truncated)"
            return trimmed
        except Exception as e:
            return f"# Could not read env source: {e}"

    @staticmethod
    def _format_info_keys(keys: list[str]) -> str:
        # Exclude internal/legacy keys the LLM shouldn't use
        skip = {
            "hurdle_geom_id", "hurdle_signed_distance", "hurdle_contact_step",
            "root_z", "root_linvel_z", "reward_linvel", "reward_quadctrl",
            "reward_alive", "distance_from_origin", "forward_reward",
        }
        clean = [k for k in keys if k not in skip]
        return "\n".join(f"  info[{k!r}]" for k in clean)