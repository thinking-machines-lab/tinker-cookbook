import pytest

from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.utils.lr_scheduling import LRSchedule, compute_schedule_lr_multiplier


@pytest.mark.parametrize("schedule", ["linear", "cosine", "constant"])
@pytest.mark.parametrize("warmup_steps", [2, 0.3, 2.5])
def test_warmup_precedes_schedule(schedule: LRSchedule, warmup_steps: int | float):
    rates = [
        compute_schedule_lr_multiplier(schedule, i, 5, warmup_steps=warmup_steps) for i in range(5)
    ]
    assert rates[:2] == [0.5, 1.0]
    assert rates[2:] == [compute_schedule_lr_multiplier(schedule, i, 3) for i in range(3)]


def test_one_is_one_warmup_step():
    assert compute_schedule_lr_multiplier("linear", 2, 5, warmup_steps=1.0) == 0.75


def test_negative_warmup_steps():
    with pytest.raises(ConfigurationError, match="warmup_steps"):
        compute_schedule_lr_multiplier("linear", 0, 5, warmup_steps=-1)
