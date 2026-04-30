"""
Abstract reward interface so manual, learned, or LLM-generated rewards can be
swapped without changing the environment physics loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray


class BaseReward(ABC):
    """
    Reward modules implement a single entry point that consumes MuJoCo ``MjData``,
    the last action, and an ``info`` dict populated by the environment.

    The environment is responsible for stepping physics *before* calling
    ``calculate``, so ``data`` reflects the post-step state.
    """

    @abstractmethod
    def calculate(
        self,
        data: Any,
        action: NDArray[np.floating],
        info: dict[str, Any],
    ) -> float:
        """
        Return a scalar reward for the transition that just occurred.

        Args:
            data: MuJoCo ``MjData`` after ``mj_step`` (same as ``env.data``).
            action: Control vector applied this step (same dtype/shape as env).
            info: Context built by ``HurdleHumanoidEnv.step`` (velocities, contact
                flags, ``hurdle_geom_id``, etc.). Implementations should tolerate
                missing keys when used outside the hurdle env.
        """
        raise NotImplementedError
