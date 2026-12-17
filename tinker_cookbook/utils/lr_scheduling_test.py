import pytest

from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.utils.lr_scheduling import LRSchedule, compute_schedule_lr_multiplier


@pytest.mark.parametrize("schedule", ["linear", "cosine", "constant"])
def test_warmup_precedes_schedule(schedule: LRSchedule):
    rates = [compute_schedule_lr_multiplier(schedule, i, 5, warmup_ratio=0.3) for i in range(5)]
    assert rates[:2] == [0.5, 1.0]
    assert rates[2:] == [compute_schedule_lr_multiplier(schedule, i, 3) for i in range(3)]


@pytest.mark.parametrize("ratio", [-0.1, 1.0])
def test_invalid_warmup_ratio(ratio: float):
    with pytest.raises(ConfigurationError, match="warmup_ratio"):
        compute_schedule_lr_multiplier("linear", 0, 5, warmup_ratio=ratio)
