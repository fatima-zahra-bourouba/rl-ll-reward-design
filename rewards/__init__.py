"""Pluggable reward modules for the hurdle Humanoid task."""

from llm_rl_framework.rewards.base_reward import BaseReward
from llm_rl_framework.rewards.deepmimic_imitation_reward import (
    DeepMimicImitationReward,
    ReferenceMotion,
    load_reference_motion,
)
from llm_rl_framework.rewards.manual_phased_reward import ManualPhasedReward

__all__ = [
    "BaseReward",
    "ManualPhasedReward",
    "DeepMimicImitationReward",
    "ReferenceMotion",
    "load_reference_motion",
]
