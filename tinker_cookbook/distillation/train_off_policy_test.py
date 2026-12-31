from __future__ import annotations

from typing import Any

import pytest

from tinker_cookbook.distillation.train_off_policy import _CompositeSupervisedDataset
from tinker_cookbook.exceptions import ConfigurationError


class _DummyDataset:
    def __init__(self, domain: str, batch_len: int = 64, num_batches: int = 10) -> None:
        self._domain = domain
        self._batch_len = batch_len
        self._num_batches = num_batches

    def get_batch(self, index: int) -> list[Any]:
        return [f"{self._domain}:{index}:{i}" for i in range(self._batch_len)]

    def __len__(self) -> int:
        return self._num_batches


@pytest.mark.parametrize(
    ("weights", "batch_size", "expected_counts"),
    [
        # Previously produced [2, 2, 2, -1], causing negative slicing batch[:-1] -> 69 datums.
        ([10.0, 10.0, 10.0, 1.0], 5, [2, 1, 1, 1]),
        # Previously produced [2, 2, 0], starving the final domain.
        ([3.0, 3.0, 1.0], 4, [2, 1, 1]),
        # Extreme skew at minimum valid batch_size gives 1 per domain.
        ([100.0, 1.0, 1.0, 1.0, 1.0], 5, [1, 1, 1, 1, 1]),
        # Exact proportional allocation is preserved.
        ([50.0, 49.0, 1.0], 100, [50, 49, 1]),
        # Single domain takes full batch.
        ([2.5], 16, [16]),
    ],
)
def test_composite_dataset_apportionment_and_routing(
    weights: list[float], batch_size: int, expected_counts: list[int]
) -> None:
    datasets: list[Any] = [_DummyDataset(f"d{i}") for i in range(len(weights))]
    composite = _CompositeSupervisedDataset(datasets, weights, batch_size)

    assert composite._counts == expected_counts
    assert sum(composite._counts) == batch_size
    assert all(c >= 1 for c in composite._counts)

    datums, teacher_indices = composite.get_batch(0)
    assert len(datums) == batch_size
    assert len(teacher_indices) == batch_size
    for domain_idx, count in enumerate(expected_counts):
        assert teacher_indices.count(domain_idx) == count


def test_composite_dataset_empty() -> None:
    composite = _CompositeSupervisedDataset([], [], batch_size=0)
    assert len(composite) == 0
    assert composite.get_batch(0) == ([], [])


@pytest.mark.parametrize(
    ("n_datasets", "weights", "batch_size", "match"),
    [
        (2, [1.0], 4, "must match number of weights"),
        (3, [1.0, 1.0, 1.0], 2, "must be >= number of domains"),
        (2, [1.0, 0.0], 4, "finite and positive"),
        (2, [1.0, -0.5], 4, "finite and positive"),
        (2, [1.0, float("nan")], 4, "finite and positive"),
        (2, [1.0, float("inf")], 4, "finite and positive"),
    ],
)
def test_composite_dataset_rejects_invalid_config(
    n_datasets: int, weights: list[float], batch_size: int, match: str
) -> None:
    datasets: list[Any] = [_DummyDataset(f"d{i}") for i in range(n_datasets)]
    with pytest.raises(ConfigurationError, match=match):
        _CompositeSupervisedDataset(datasets, weights, batch_size)
