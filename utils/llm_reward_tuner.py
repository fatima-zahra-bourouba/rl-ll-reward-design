"""
LLM-driven reward parameter tuning (safe-by-default).

Tunes scalar parameters of an existing reward module in-place during
training using summarized state + training diagnostics.

BUG FIX: Added _safe_clamp() to enforce per-parameter delta limits and
hard min/max bounds before applying any LLM-proposed values.
This prevents a single hallucinated response from destabilising training.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


# ── Safety bounds ──────────────────────────────────────────────────────────
# LLM cannot move any parameter outside these hard ranges.
_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "_forward_w":       (0.5,  8.0),
    "_ctrl_w":          (0.01, 1.0),
    "_healthy":         (1.0,  10.0),
    "_contact_penalty": (-20.0, -0.5),
    "_far_th":          (0.5,  3.0),
    "_near_hi":         (0.3,  2.5),
    "_near_lo":         (-1.0, 0.0),
    "_vz_w":            (0.5,  8.0),
    "_hz_w":            (0.5,  5.0),
    "_z_ref":           (0.9,  1.6),
    "_past_fwd_w":      (0.3,  2.0),
    "w_pose":           (0.1,  2.0),
    "w_vel":            (0.01, 0.5),
    "w_alive":          (0.0,  0.1),
    "k_pose":           (0.5,  10.0),
    "k_vel":            (0.01, 1.0),
}

# Maximum fractional change allowed per tuning call (±20%)
_MAX_DELTA_FRAC: float = 0.20


def _safe_clamp(
    proposed: dict[str, float],
    current: dict[str, float],
) -> dict[str, float]:
    """
    For each key in proposed:
      1. Reject if not in _PARAM_BOUNDS (unknown/unsafe key).
      2. Clamp delta to ±_MAX_DELTA_FRAC * |current_value|.
      3. Clamp result to hard [lo, hi] range.

    Returns only accepted, clamped values.
    """
    out: dict[str, float] = {}
    for k, v in proposed.items():
        if k not in _PARAM_BOUNDS:
            continue
        lo, hi = _PARAM_BOUNDS[k]
        curr = current.get(k, v)
        max_delta = _MAX_DELTA_FRAC * max(abs(curr), 1e-6)
        delta = float(np.clip(v - curr, -max_delta, max_delta))
        out[k] = float(np.clip(curr + delta, lo, hi))
    return out


@dataclass
class LLMRewardTunerConfig:
    enabled: bool = False
    tune_every_steps: int = 50_000
    window_steps: int = 10_000
    allowed_param_keys: tuple[str, ...] = (
        "_forward_w", "_ctrl_w", "_healthy", "_contact_penalty",
        "_far_th", "_near_hi", "_near_lo", "_vz_w", "_hz_w",
        "_z_ref", "_past_fwd_w",
        "w_pose", "w_vel", "w_alive", "k_pose", "k_vel",
    )
    base_url: str = "https://api.openai.com/v1/chat/completions"
    api_key_env: str = "OPENAI_API_KEY"
    model: str = "gpt-4o-mini"
    timeout_sec: float = 20.0
    max_prompt_bytes: int = 25_000


class RollingStepStats:
    def __init__(self, max_steps: int) -> None:
        self.max_steps = int(max_steps)
        self._items: list[dict[str, Any]] = []

    def add(self, items: Iterable[dict[str, Any]]) -> None:
        for it in items:
            if isinstance(it, dict):
                self._items.append(it)
        if len(self._items) > self.max_steps:
            self._items = self._items[-self.max_steps:]

    def summarize(self) -> dict[str, Any]:
        if not self._items:
            return {"n_steps": 0}

        out: dict[str, Any] = {"n_steps": len(self._items)}

        def col(k: str) -> np.ndarray:
            return np.asarray(
                [_safe_float(it.get(k, it.get(_LEGACY_KEY_MAP.get(k, k), 0.0)))
                 for it in self._items],
                dtype=np.float64,
            )

        scalar_keys = ["x_velocity", "hurdle_dist", "root_height", "root_vz"]
        rate_keys = ["hurdle_contact", "hurdle_passed", "hurdle_episode_success"]

        for k in scalar_keys:
            arr = col(k)
            out[f"{k}_mean"] = float(np.mean(arr))
            out[f"{k}_p10"] = float(np.quantile(arr, 0.10))
            out[f"{k}_p50"] = float(np.quantile(arr, 0.50))
            out[f"{k}_p90"] = float(np.quantile(arr, 0.90))

        for k in rate_keys:
            arr = col(k)
            out[f"{k}_rate"] = float(np.mean(arr > 0.0))

        return out


# Map clean alias → legacy key for backwards compat in stats collection
_LEGACY_KEY_MAP: dict[str, str] = {
    "hurdle_dist": "hurdle_signed_distance",
    "hurdle_contact": "hurdle_contact_step",
    "hurdle_passed": "passed_hurdle_plane_this_episode",
    "root_height": "root_z",
    "root_vz": "root_linvel_z",
}


def _call_openai_compatible_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    payload: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    import urllib.request
    req = urllib.request.Request(
        base_url,
        data=json.dumps({"model": model, **payload}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        snippet = text[start:end + 1]
        try:
            obj = json.loads(snippet)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


class LLMRewardTuningCallback(BaseCallback):
    """
    Periodically summarizes training signals and asks the LLM for new
    reward parameter values. Applies them safely via _safe_clamp().
    """

    def __init__(self, cfg: LLMRewardTunerConfig) -> None:
        super().__init__(verbose=0)
        self.cfg = cfg
        self._stats = RollingStepStats(max_steps=cfg.window_steps)
        self._last_tune_at = 0
        self._last_llm_latency_sec: float | None = None
        # BUG FIX: track current param values so we can clamp deltas
        self._current_params: dict[str, float] = {}

    def _on_step(self) -> bool:
        if not self.cfg.enabled:
            return True

        infos = self.locals.get("infos") or []
        if isinstance(infos, (list, tuple)):
            self._stats.add(infos)

        num_timesteps = int(getattr(self, "num_timesteps", 0))
        if (num_timesteps - self._last_tune_at) < int(self.cfg.tune_every_steps):
            return True

        api_key = os.environ.get(self.cfg.api_key_env, "").strip()
        if not api_key:
            self._last_tune_at = num_timesteps
            return True

        summary = self._stats.summarize()
        prompt_obj = {
            "task": (
                "Tune reward parameters for RL training to improve hurdle success rate "
                "while avoiding contact with the hurdle."
            ),
            "constraints": {
                "only_update_allowed_keys": list(self.cfg.allowed_param_keys),
                "return_format": "JSON object mapping param_name -> numeric_value",
                "note": "Suggest SMALL changes. Max ±20% per call.",
            },
            "current_param_values": self._current_params,
            "signals": summary,
            "notes": [
                "If hurdle_contact_rate is high: increase |_contact_penalty| and _vz_w.",
                "If hurdle_passed_rate is near 0: increase _vz_w, _hz_w.",
                "If x_velocity_mean is low: increase _forward_w.",
                "Keep changes small — max 20% change per parameter per call.",
            ],
        }

        msg = json.dumps(prompt_obj, separators=(",", ":"), ensure_ascii=False)
        if len(msg.encode("utf-8")) > self.cfg.max_prompt_bytes:
            compact = {
                k: v for k, v in summary.items()
                if "_mean" in k or "_rate" in k or k == "n_steps"
            }
            prompt_obj["signals"] = compact
            msg = json.dumps(prompt_obj, separators=(",", ":"), ensure_ascii=False)

        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are optimizing an RL reward. Output only a JSON object, no prose.",
                },
                {"role": "user", "content": msg},
            ],
            "temperature": 0.2,
        }

        started = time.perf_counter()
        try:
            resp = _call_openai_compatible_chat(
                base_url=self.cfg.base_url,
                api_key=api_key,
                model=self.cfg.model,
                payload=payload,
                timeout_sec=self.cfg.timeout_sec,
            )
        except Exception as e:
            print(f"[LLMTuner] API call failed: {e}")
            self._last_tune_at = num_timesteps
            return True
        finally:
            self._last_llm_latency_sec = time.perf_counter() - started

        content = (
            resp.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        obj = _extract_json_object(str(content))
        if not obj:
            self._last_tune_at = num_timesteps
            return True

        # Coerce to floats
        raw_proposed: dict[str, float] = {}
        allowed = set(self.cfg.allowed_param_keys)
        for k, v in obj.items():
            if k in allowed and isinstance(v, (int, float, np.number)):
                raw_proposed[k] = float(v)

        if raw_proposed:
            # BUG FIX: apply safety clamping before touching the env
            safe_params = _safe_clamp(raw_proposed, self._current_params)
            self._current_params.update(safe_params)

            if safe_params:
                self.training_env.env_method("set_reward_params", safe_params)
                for k, v in safe_params.items():
                    self.logger.record(f"llm_reward/{k}", float(v))
                if self._last_llm_latency_sec is not None:
                    self.logger.record(
                        "llm_reward/latency_sec",
                        float(self._last_llm_latency_sec),
                    )

        self._last_tune_at = num_timesteps
        return True