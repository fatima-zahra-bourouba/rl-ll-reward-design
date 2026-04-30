"""
Seed reward function for Eureka warm-start.

This is a manually written baseline that gets passed via
--seed-reward rewards/seed_reward.py to initialize the Eureka loop.
The LLM will iteratively improve on this over training.

Uses only the clean info key aliases defined in HurdleHumanoidEnv.info_keys.
"""
import numpy as np
import math


def calculate(data, action, info: dict) -> float:
    # --- Core locomotion ---
    x_vel = float(info.get("x_velocity", 0.0))
    r_forward = 1.5 * x_vel  # reward walking forward

    # --- Alive bonus: cut episode if fallen ---
    height = float(info.get("root_height", 1.0))
    r_alive = 1.0 if height > 0.6 else -2.0

    # --- Control cost: penalise energy waste ---
    r_ctrl = -0.05 * float(np.sum(np.square(action)))

    # --- Hurdle approach: reward closing distance ---
    dist = float(info.get("hurdle_dist", 10.0))
    passed = bool(info.get("hurdle_passed", False))
    if not passed:
        r_approach = max(0.0, 1.0 - abs(dist) / 4.0)
    else:
        r_approach = 0.0  # stop approach reward once cleared

    # --- Hurdle clearance: one-shot bonus for passing the plane ---
    r_clear = 2.0 if passed else 0.0

    # --- Contact penalty: heavily penalise hitting the hurdle ---
    r_contact = -2.0 if bool(info.get("hurdle_contact", False)) else 0.0

    # --- Lift reward: encourage upward velocity when close to hurdle ---
    near_hurdle = abs(dist) < 1.2
    vz = float(info.get("root_vz", 0.0))
    r_lift = 0.6 * max(0.0, vz) if near_hurdle else 0.0

    return r_forward + r_alive + r_ctrl + r_approach + r_clear + r_contact + r_lift