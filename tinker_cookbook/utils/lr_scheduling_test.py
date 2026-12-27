import pytest

from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.utils.lr_scheduling import LRSchedule, compute_schedule_lr_multiplier


@pytest.mark.parametrize("schedule", ["linear", "cosine", "constant"])
@pytest.mark.parametrize("warmup_steps", [4, 0.5, 4.5])
def test_warmup_precedes_schedule(schedule: LRSchedule, warmup_steps: int | float):
    rates = [
        compute_schedule_lr_multiplier(schedule, i, 7, warmup_steps=warmup_steps) for i in range(7)
    ]
    assert rates[:5] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert rates[4:] == [compute_schedule_lr_multiplier(schedule, i, 3) for i in range(3)]


def test_one_is_one_warmup_step():
    assert compute_schedule_lr_multiplier("linear", 2, 5, warmup_steps=1.0) == 0.75


def test_negative_warmup_steps():
    with pytest.raises(ConfigurationError, match="warmup_steps"):
        compute_schedule_lr_multiplier("linear", 0, 5, warmup_steps=-1)
