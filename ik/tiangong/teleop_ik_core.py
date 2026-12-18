"""Limit utilities used by the Tiangong position-only mode."""

import numpy as np


def apply_joint_safety(
    q_next: np.ndarray,
    q_ref: np.ndarray,
    limits: list[tuple[float, float]],
    max_step: float,
    smoothing_alpha: float,
) -> tuple[np.ndarray, bool]:
    """安全层：限位、单步速度限制和平滑。

    遥操作不是追求单帧到位，而是追求连续可控；因此这里以 `q_ref` 为中心限制每帧最大变化。
    """

    if not np.all(np.isfinite(q_next)):
        return clip_to_limits(q_ref, limits), True

    lower = np.asarray([item[0] for item in limits], dtype=float)
    upper = np.asarray([item[1] for item in limits], dtype=float)
    q_ref_safe = np.clip(q_ref, lower, upper)
    q_limited = np.clip(q_next, lower, upper)
    q_step_limited = np.clip(q_limited, q_ref_safe - max_step, q_ref_safe + max_step)
    q_step_limited = np.clip(q_step_limited, lower, upper)
    alpha = float(np.clip(smoothing_alpha, 0.0, 1.0))
    q_smooth = alpha * q_step_limited + (1.0 - alpha) * q_ref_safe
    q_safe = np.clip(q_smooth, lower, upper)
    limited = not np.allclose(q_safe, q_next, atol=1e-8) or not np.allclose(q_ref_safe, q_ref, atol=1e-8)
    return q_safe, limited


def clip_to_limits(q: np.ndarray, limits: list[tuple[float, float]]) -> np.ndarray:
    lower = np.asarray([item[0] for item in limits], dtype=float)
    upper = np.asarray([item[1] for item in limits], dtype=float)
    return np.clip(np.asarray(q, dtype=float), lower, upper)
