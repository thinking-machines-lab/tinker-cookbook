import logging
import math
from typing import Literal

from tinker_cookbook.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


LRSchedule = Literal["linear", "cosine", "constant"]
"""Type alias for supported learning-rate schedule names."""


def compute_schedule_lr_multiplier(
    lr_schedule: LRSchedule, step: int, total_steps: int, *, warmup_steps: int | float = 0
) -> float:
    """Compute the learning-rate multiplier for a given step.

    The returned value should be multiplied by the base learning rate to
    obtain the effective LR at this step.

    Args:
        lr_schedule (LRSchedule): One of ``"linear"``, ``"cosine"``, or
            ``"constant"``.
        step (int): Current training step (0-indexed).
        total_steps (int): Total number of training steps, including warmup.
        warmup_steps (int | float): Values below 1 are fractions of total steps,
            rounded up to the next whole training step. Values of 1 or more are
            truncated to whole steps.
            With warmup enabled, the learning rate starts at zero.

    Returns:
        float: Multiplier in ``[0, 1]`` to apply to the base learning rate.

    Raises:
        ConfigurationError: If the schedule, step count, or warmup duration is invalid.

    Example::

        base_lr = 1e-4
        effective_lr = base_lr * compute_schedule_lr_multiplier("cosine", step=50, total_steps=100)
    """
    if total_steps <= 0:
        raise ConfigurationError(f"total_steps must be positive, got {total_steps}")
    if not 0 <= warmup_steps < math.inf:
        raise ConfigurationError(f"warmup_steps must be finite and nonnegative, got {warmup_steps}")

    warmup_steps = math.ceil(total_steps * warmup_steps) if warmup_steps < 1 else int(warmup_steps)
    if step < warmup_steps:
        return step / warmup_steps

    step -= warmup_steps
    total_steps -= warmup_steps
    if lr_schedule == "linear":
        return 1 - step / total_steps
    elif lr_schedule == "cosine":
        return 0.5 * (1 + math.cos(math.pi * step / total_steps))
    elif lr_schedule == "constant":
        return 1
    else:
        raise ConfigurationError(f"Unknown learning rate schedule: {lr_schedule}")
