"""Task order and train/eval split of the Harbor dataset builders."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tinker_cookbook.recipes.harbor_rl.harbor_env import (
    HarborDatasetBuilder,
    HarborEnvGroupBuilder,
    HarborTask,
    hold_out_eval_tasks,
)
from tinker_cookbook.recipes.harbor_rl.train import (
    HarborRelayDatasetBuilder,
    HarborRelayGroupBuilder,
)
from tinker_cookbook.rl.metric_util import dataset_to_rollout_loops
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder

BATCH_SIZE = 4
GROUP_SIZE = 3

HarborGroup = HarborEnvGroupBuilder | HarborRelayGroupBuilder


def _direct_builder(**kwargs: Any) -> RLDatasetBuilder:
    return HarborDatasetBuilder(
        batch_size=BATCH_SIZE, group_size=GROUP_SIZE, model_name="Qwen/Qwen3.5-4B", **kwargs
    )


def _relay_builder(**kwargs: Any) -> RLDatasetBuilder:
    return HarborRelayDatasetBuilder(
        batch_size=BATCH_SIZE,
        group_size=GROUP_SIZE,
        model_name="Qwen/Qwen3.5-4B",
        harbor_server_url="http://127.0.0.1:8390",
        **kwargs,
    )


both_builders = pytest.mark.parametrize(
    "make_builder", [_direct_builder, _relay_builder], ids=["direct", "relay"]
)


def _tasks(prefix: str, count: int) -> list[HarborTask]:
    return [
        HarborTask(
            task_name=f"{prefix}-{i:02d}",
            instruction=f"Solve {prefix} {i}",
            task_dir=Path(f"{prefix}-{i:02d}"),
        )
        for i in range(count)
    ]


def _groups(dataset: RLDataset) -> list[HarborGroup]:
    groups: list[HarborGroup] = []
    for group in dataset_to_rollout_loops(dataset):
        assert isinstance(group, HarborGroup)
        groups.append(group)
    return groups


def _task_names(dataset: RLDataset) -> list[str]:
    return [group.task.task_name for group in _groups(dataset)]


def _settings(group: HarborGroup) -> dict[str, Any]:
    """Everything a rollout group is configured with besides its task and size."""
    return {
        name: value for name, value in vars(group).items() if name not in ("task", "group_size")
    }


@both_builders
@pytest.mark.asyncio
async def test_training_tasks_are_shuffled_in_an_order_fixed_by_the_seed(
    make_builder: Callable[..., RLDatasetBuilder],
) -> None:
    tasks = _tasks("train", 20)
    input_names = [task.task_name for task in tasks]

    default_dataset, _ = await make_builder(tasks=tasks)()
    default_names = _task_names(default_dataset)

    assert sorted(default_names) == input_names
    assert default_names != input_names
    assert [group.group_size for group in _groups(default_dataset)] == [GROUP_SIZE] * 20
    assert [len(default_dataset.get_batch(i)) for i in range(len(default_dataset))] == [
        BATCH_SIZE
    ] * 5

    # The same seed gives the same order on every build; another seed gives another order.
    assert _task_names((await make_builder(tasks=tasks)())[0]) == default_names
    assert _task_names((await make_builder(tasks=tasks, seed=0)())[0]) == default_names
    other_names = _task_names((await make_builder(tasks=tasks, seed=1)())[0])
    assert sorted(other_names) == input_names
    assert other_names != default_names

    # The caller's list keeps its order.
    assert [task.task_name for task in tasks] == input_names


@both_builders
@pytest.mark.parametrize("eval_tasks", [None, []])
@pytest.mark.asyncio
async def test_without_eval_tasks_there_is_no_eval_dataset(
    make_builder: Callable[..., RLDatasetBuilder], eval_tasks: list[HarborTask] | None
) -> None:
    tasks = _tasks("train", 5)
    builder = (
        make_builder(tasks=tasks)
        if eval_tasks is None
        else make_builder(tasks=tasks, eval_tasks=eval_tasks)
    )

    train_dataset, eval_dataset = await builder()

    assert eval_dataset is None
    assert sorted(_task_names(train_dataset)) == [task.task_name for task in tasks]


@pytest.mark.parametrize(
    ("make_builder", "group_type"),
    [(_direct_builder, HarborEnvGroupBuilder), (_relay_builder, HarborRelayGroupBuilder)],
    ids=["direct", "relay"],
)
@pytest.mark.asyncio
async def test_eval_tasks_roll_out_once_each_in_the_given_order_like_training_groups(
    make_builder: Callable[..., RLDatasetBuilder], group_type: type
) -> None:
    tasks = _tasks("train", 20)
    eval_tasks = _tasks("eval", 20)
    eval_names = [task.task_name for task in eval_tasks]

    train_dataset, eval_dataset = await make_builder(tasks=tasks, eval_tasks=eval_tasks, seed=3)()

    assert eval_dataset is not None
    assert _task_names(eval_dataset) == eval_names
    assert sorted(_task_names(train_dataset)) == [task.task_name for task in tasks]

    (train_settings, *other_train_settings) = [_settings(group) for group in _groups(train_dataset)]
    assert all(settings == train_settings for settings in other_train_settings)
    for group in _groups(eval_dataset):
        # Eval groups are the same kind of rollout group as training groups, with the
        # same settings; only the task and the number of rollouts differ.
        assert type(group) is group_type
        assert group.group_size == 1
        assert _settings(group) == train_settings

    # The eval order does not depend on the training seed.
    _, reseeded_eval_dataset = await make_builder(tasks=tasks, eval_tasks=eval_tasks, seed=4)()
    assert reseeded_eval_dataset is not None
    assert _task_names(reseeded_eval_dataset) == eval_names
    assert [task.task_name for task in eval_tasks] == eval_names


def test_hold_out_eval_tasks_splits_every_task_into_exactly_one_list() -> None:
    tasks = _tasks("task", 10)
    names = [task.task_name for task in tasks]

    train_tasks, eval_tasks = hold_out_eval_tasks(tasks, 3)

    train_names = [task.task_name for task in train_tasks]
    eval_names = [task.task_name for task in eval_tasks]
    assert len(eval_names) == 3
    assert sorted(train_names + eval_names) == names
    # Both lists keep the input order, and the input list is left alone.
    assert train_names == sorted(train_names)
    assert eval_names == sorted(eval_names)
    assert [task.task_name for task in tasks] == names
    # The held-out tasks are not simply the first or last ones.
    assert eval_names not in (names[:3], names[-3:])


def test_hold_out_eval_tasks_holds_out_the_same_tasks_every_time() -> None:
    tasks = _tasks("task", 10)

    assert hold_out_eval_tasks(tasks, 3) == hold_out_eval_tasks(tasks, 3)


def test_hold_out_eval_tasks_holds_out_nothing_for_a_count_of_zero() -> None:
    tasks = _tasks("task", 10)

    assert hold_out_eval_tasks(tasks, 0) == (tasks, [])


@pytest.mark.parametrize("num_eval_tasks", [-1, 10, 11])
def test_hold_out_eval_tasks_rejects_a_count_that_is_negative_or_leaves_nothing_to_train_on(
    num_eval_tasks: int,
) -> None:
    with pytest.raises(
        ValueError,
        match=rf"^num_eval_tasks must be at least 0 and smaller than the number of tasks \(10\), "
        rf"so that some tasks are left to train on; got {num_eval_tasks}$",
    ):
        hold_out_eval_tasks(_tasks("task", 10), num_eval_tasks)
