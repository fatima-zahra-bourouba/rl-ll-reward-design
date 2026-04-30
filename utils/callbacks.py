"""
SB3 training callbacks for the hurdle humanoid project.

HurdleDiagnosticsCallback  — logs hurdle contact/success rates to TensorBoard.
EurekaCallback             — feeds rolling training stats to EurekaRewardGenerator
                             and logs all metrics to TensorBoard.
CheckpointWithPathCallback — saves model and notifies EurekaRewardGenerator of
                             the new path so evaluate_candidate.py can load it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class HurdleDiagnosticsCallback(BaseCallback):
    """
    Logs rolling hurdle diagnostics to TensorBoard every `log_every` steps.
    Reads from both clean alias keys and legacy key names for robustness.
    """

    def __init__(self, log_every: int = 2048, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self._log_every = log_every
        self._buffer: list[dict[str, Any]] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if infos:
            self._buffer.extend(infos)

        if len(self._buffer) >= self._log_every:
            self._flush()
        return True

    def _flush(self) -> None:
        if not self._buffer:
            return
        buf = self._buffer

        def rate(key: str, fallback: str = "") -> float:
            vals = [
                float(b.get(key, b.get(fallback, False)))
                for b in buf
            ]
            return float(np.mean([v > 0 for v in vals])) if vals else 0.0

        def mean(key: str, fallback: str = "") -> float:
            vals = [
                float(b.get(key, b.get(fallback, 0.0)))
                for b in buf
            ]
            return float(np.mean(vals)) if vals else 0.0

        self.logger.record("hurdle/contact_rate",
                           rate("hurdle_contact", "hurdle_contact_step"))
        self.logger.record("hurdle/pass_rate",
                           rate("hurdle_passed", "passed_hurdle_plane_this_episode"))
        self.logger.record("hurdle/success_rate",
                           rate("hurdle_episode_success"))
        self.logger.record("hurdle/mean_x_velocity",
                           mean("x_velocity"))
        self.logger.record("hurdle/mean_dist_to_hurdle",
                           mean("hurdle_dist", "hurdle_signed_distance"))
        self.logger.record("hurdle/mean_root_height",
                           mean("root_height", "root_z"))
        self.logger.record("hurdle/mean_root_vz",
                           mean("root_vz", "root_linvel_z"))

        self._buffer = []


class EurekaCallback(BaseCallback):
    """
    Feeds rolling training statistics to EurekaRewardGenerator every step,
    and logs all relevant metrics to TensorBoard.

    The generator runs its LLM + subprocess evaluation on a background thread
    so training is never blocked.
    """

    def __init__(
        self,
        generator: Any,                  # EurekaRewardGenerator
        stats_window: int = 10_000,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self._generator = generator
        self._window = stats_window
        self._buffer: list[dict[str, Any]] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if infos:
            self._buffer.extend(infos)

        # Keep only the last `window` entries to bound memory
        if len(self._buffer) > self._window:
            self._buffer = self._buffer[-self._window:]

        if self._buffer:
            stats = self._compute_stats()
            self._generator.update_stats(stats)
            self._generator.on_step(len(infos) if infos else 1)

            # TensorBoard
            for k, v in stats.items():
                self.logger.record(f"eureka/{k}", v)

        return True

    def _compute_stats(self) -> dict[str, float]:
        buf = self._buffer

        def safe_mean(key: str, fallback: str = "") -> float:
            vals = [
                float(b.get(key, b.get(fallback, 0.0)))
                for b in buf
                if key in b or (fallback and fallback in b)
            ]
            return float(np.mean(vals)) if vals else 0.0

        def safe_rate(key: str, fallback: str = "") -> float:
            vals = [
                float(b.get(key, b.get(fallback, False)))
                for b in buf
            ]
            return float(np.mean([v > 0 for v in vals])) if vals else 0.0

        return {
            "mean_x_velocity":    safe_mean("x_velocity"),
            "mean_root_height":   safe_mean("root_height", "root_z"),
            "mean_root_vz":       safe_mean("root_vz", "root_linvel_z"),
            "mean_hurdle_dist":   safe_mean("hurdle_dist", "hurdle_signed_distance"),
            "hurdle_contact_rate":safe_rate("hurdle_contact", "hurdle_contact_step"),
            "hurdle_pass_rate":   safe_rate("hurdle_passed", "passed_hurdle_plane_this_episode"),
            "hurdle_success_rate":safe_rate("hurdle_episode_success"),
        }


class CheckpointWithPathCallback(BaseCallback):
    """
    Saves the model every `save_freq` steps and notifies the
    EurekaRewardGenerator of the new checkpoint path so that
    evaluate_candidate.py can load it for offline evaluation.
    """

    def __init__(
        self,
        save_freq: int,
        save_path: str,
        name_prefix: str = "model_checkpoint",
        generator: Optional[Any] = None,   # EurekaRewardGenerator | None
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self._save_freq = save_freq
        self._save_path = Path(save_path)
        self._name_prefix = name_prefix
        self._generator = generator
        self._save_path.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps % self._save_freq == 0:
            path = self._save_path / f"{self._name_prefix}_{self.num_timesteps}_steps"
            self.model.save(str(path))
            zip_path = str(path) + ".zip"
            if self.verbose >= 1:
                print(f"[Checkpoint] Saved model to {zip_path}")
            if self._generator is not None:
                self._generator.update_model_path(zip_path)
        return True