"""Task order and train/eval split of the Harbor dataset builders, and dataset loading."""

import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from tml_renderers import renderers

from tinker_cookbook.recipes.harbor_rl import harbor_env
from tinker_cookbook.recipes.harbor_rl.harbor_env import (
    HarborDatasetBuilder,
    HarborEnvGroupBuilder,
    HarborTask,
    hold_out_eval_tasks,
    load_harbor_tasks,
    resolve_harbor_tasks,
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
        batch_size=BATCH_SIZE,
        group_size=GROUP_SIZE,
        renderer=renderers.Qwen35(),
        **kwargs,
    )


def _relay_builder(**kwargs: Any) -> RLDatasetBuilder:
    return HarborRelayDatasetBuilder(
        batch_size=BATCH_SIZE,
        group_size=GROUP_SIZE,
        model_name="Qwen/Qwen3.5-4B",
        renderer=renderers.Qwen35(),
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


def _write_task(task_dir: Path, name: str) -> None:
    task_dir.mkdir(parents=True)
    (task_dir / "instruction.md").write_text(f"Solve {name}")
    (task_dir / "task.toml").write_text(f'[task]\nname = "my-org/{name}"\n')


def _written_task(task_dir: Path, name: str) -> HarborTask:
    """The task that loading a folder written by ``_write_task`` gives."""
    return HarborTask(
        task_name=name,
        instruction=f"Solve {name}",
        task_dir=task_dir,
        config={"task": {"name": f"my-org/{name}"}},
    )


def write_dataset(folder: Path, task_names: list[str]) -> None:
    """Write a Harbor dataset folder: one folder per task under ``folder``."""
    for name in task_names:
        _write_task(folder / name, name)


@dataclass(frozen=True)
class _FakeTaskId:
    name: str

    def get_name(self) -> str:
        return self.name


@dataclass(frozen=True)
class _FakeDownloadedItem:
    id: _FakeTaskId
    downloaded_path: Path


@dataclass
class FakeDatasetClient:
    """Stands in for a Harbor dataset client: "downloads" the datasets it was given."""

    datasets: dict[str, list[_FakeDownloadedItem]] = field(default_factory=dict)
    downloaded: list[str] = field(default_factory=list)

    async def download_dataset(self, name: str) -> list[_FakeDownloadedItem]:
        self.downloaded.append(name)
        if name not in self.datasets:
            raise ValueError(f"Dataset {name} not found")
        return self.datasets[name]

    def add_hub_dataset(self, cache: Path, name: str, task_names: list[str]) -> list[HarborTask]:
        """Cache a Harbor Hub dataset as Harbor does, and return its tasks sorted by name.

        Harbor caches each Hub task in a folder named after its content hash.
        """
        items = []
        for task_name in task_names:
            task_dir = cache / "packages" / "my-org" / task_name / f"sha-of-{task_name}"
            _write_task(task_dir, task_name)
            items.append(_FakeDownloadedItem(_FakeTaskId(f"my-org/{task_name}"), task_dir))
        self.datasets[name] = items
        return [_written_task(item.downloaded_path, item.id.name.split("/")[1]) for item in items]


def install_fake_harbor_datasets(
    monkeypatch: pytest.MonkeyPatch, hub: FakeDatasetClient, registry: FakeDatasetClient
) -> None:
    """Make Harbor's Hub client ``hub`` and its registry client ``registry``."""
    package = types.ModuleType("harbor.registry.client.package")
    monkeypatch.setattr(package, "PackageDatasetClient", lambda: hub, raising=False)
    factory = types.ModuleType("harbor.registry.client.factory")
    monkeypatch.setattr(
        factory,
        "RegistryClientFactory",
        types.SimpleNamespace(create=lambda: registry),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, factory.__name__, factory)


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


def _no_harbor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make importing Harbor's dataset clients fail, as when harbor is not installed."""
    monkeypatch.setitem(sys.modules, "harbor.registry.client.package", None)
    monkeypatch.setitem(sys.modules, "harbor.registry.client.factory", None)


@pytest.fixture
def dataset_places(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    """An empty working directory and an empty Harbor cache folder, as ``(cwd, cache)``."""
    cwd, cache = tmp_path / "cwd", tmp_path / "cache"
    cwd.mkdir()
    cache.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(harbor_env, "HARBOR_CACHE_DIR", cache)
    return cwd, cache


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dataset", "folder"),
    [
        ("my-dataset", "cwd/my-dataset"),
        ("./downloads/my-dataset", "cwd/downloads/my-dataset"),
        ("{tmp_path}/elsewhere/my-dataset", "elsewhere/my-dataset"),
        ("my-dataset-1.0/my-dataset", "cache/my-dataset-1.0/my-dataset"),
    ],
    ids=["folder in cwd", "relative path", "absolute path", "cache folder name"],
)
async def test_tasks_load_from_a_folder_path_or_a_cache_folder_name(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dataset_places: tuple[Path, Path],
    dataset: str,
    folder: str,
) -> None:
    _no_harbor(monkeypatch)
    dataset = dataset.format(tmp_path=tmp_path)
    write_dataset(tmp_path / folder, ["task-b", "task-a"])

    tasks = load_harbor_tasks(dataset)

    assert [task.task_name for task in tasks] == ["task-a", "task-b"]
    assert [task.task_dir.resolve() for task in tasks] == [
        tmp_path / folder / "task-a",
        tmp_path / folder / "task-b",
    ]
    assert tasks == [_written_task(task.task_dir, task.task_name) for task in tasks]
    assert await resolve_harbor_tasks(dataset) == tasks


def test_a_home_relative_path_loads_from_the_home_folder(
    monkeypatch: pytest.MonkeyPatch, dataset_places: tuple[Path, Path], tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    write_dataset(tmp_path / "home" / "my-dataset", ["task-a"])

    assert load_harbor_tasks("~/my-dataset") == [
        _written_task(tmp_path / "home" / "my-dataset" / "task-a", "task-a")
    ]


@pytest.mark.asyncio
async def test_a_folder_in_the_working_directory_wins_over_the_cache_and_harbor(
    monkeypatch: pytest.MonkeyPatch, dataset_places: tuple[Path, Path]
) -> None:
    cwd, cache = dataset_places
    hub = FakeDatasetClient()
    hub.add_hub_dataset(cache, "my-org/my-dataset", ["hub-task"])
    install_fake_harbor_datasets(monkeypatch, hub, FakeDatasetClient())
    write_dataset(cwd / "my-org" / "my-dataset", ["cwd-task"])
    write_dataset(cache / "my-org" / "my-dataset", ["cache-task"])

    tasks = await resolve_harbor_tasks("my-org/my-dataset")

    assert tasks == load_harbor_tasks("my-org/my-dataset")
    assert [task.task_name for task in tasks] == ["cwd-task"]
    assert hub.downloaded == []


@pytest.mark.asyncio
async def test_a_cache_folder_wins_over_harbor(
    monkeypatch: pytest.MonkeyPatch, dataset_places: tuple[Path, Path]
) -> None:
    _, cache = dataset_places
    hub = FakeDatasetClient()
    hub.add_hub_dataset(cache, "my-org/my-dataset", ["hub-task"])
    install_fake_harbor_datasets(monkeypatch, hub, FakeDatasetClient())
    write_dataset(cache / "my-org" / "my-dataset", ["cache-task"])

    tasks = await resolve_harbor_tasks("my-org/my-dataset")

    assert [task.task_name for task in tasks] == ["cache-task"]
    assert hub.downloaded == []


def test_load_harbor_tasks_names_both_folders_it_looked_for(
    dataset_places: tuple[Path, Path],
) -> None:
    _, cache = dataset_places

    with pytest.raises(FileNotFoundError) as error:
        load_harbor_tasks("my-org/my-dataset")

    assert str(error.value) == f"There is no folder my-org/my-dataset or {cache}/my-org/my-dataset."


@pytest.mark.asyncio
@pytest.mark.parametrize("dataset", ["my-org/my-dataset", "my-org/my-dataset@v2"])
async def test_a_harbor_hub_name_downloads_the_dataset_from_harbor_hub(
    monkeypatch: pytest.MonkeyPatch, dataset_places: tuple[Path, Path], dataset: str
) -> None:
    _, cache = dataset_places
    hub, registry = FakeDatasetClient(), FakeDatasetClient()
    hub_tasks = hub.add_hub_dataset(cache, dataset, ["task-b", "task-a"])
    install_fake_harbor_datasets(monkeypatch, hub, registry)

    tasks = await resolve_harbor_tasks(dataset)

    assert [task.task_name for task in tasks] == ["task-a", "task-b"]
    assert tasks == sorted(hub_tasks, key=lambda task: task.task_name)
    assert [task.task_dir.name for task in tasks] == ["sha-of-task-a", "sha-of-task-b"]
    assert (hub.downloaded, registry.downloaded) == ([dataset], [])


@pytest.mark.asyncio
async def test_a_name_without_an_organization_downloads_from_the_harbor_registry(
    monkeypatch: pytest.MonkeyPatch, dataset_places: tuple[Path, Path]
) -> None:
    _, cache = dataset_places
    task_dirs = [cache / "Xa12" / "task-b", cache / "Yb34" / "task-a"]
    for task_dir in task_dirs:
        _write_task(task_dir, task_dir.name)
    hub = FakeDatasetClient()
    registry = FakeDatasetClient(
        {
            "my-dataset@1.0": [
                _FakeDownloadedItem(_FakeTaskId(task_dir.name), task_dir) for task_dir in task_dirs
            ]
        }
    )
    install_fake_harbor_datasets(monkeypatch, hub, registry)

    tasks = await resolve_harbor_tasks("my-dataset@1.0")

    assert tasks == [
        _written_task(cache / "Yb34" / "task-a", "task-a"),
        _written_task(cache / "Xa12" / "task-b", "task-b"),
    ]
    assert (hub.downloaded, registry.downloaded) == ([], ["my-dataset@1.0"])


@pytest.mark.asyncio
async def test_a_dataset_that_is_no_folder_and_not_on_harbor_says_where_it_looked(
    monkeypatch: pytest.MonkeyPatch, dataset_places: tuple[Path, Path]
) -> None:
    _, cache = dataset_places
    install_fake_harbor_datasets(monkeypatch, FakeDatasetClient(), FakeDatasetClient())

    with pytest.raises(ValueError) as error:
        await resolve_harbor_tasks("my-org/typo")

    assert str(error.value) == (
        f"There is no folder my-org/typo or {cache}/my-org/typo, and Harbor has no dataset "
        "'my-org/typo': Dataset my-org/typo not found"
    )


@pytest.mark.asyncio
async def test_a_dataset_name_without_harbor_installed_says_how_to_proceed(
    monkeypatch: pytest.MonkeyPatch, dataset_places: tuple[Path, Path]
) -> None:
    _, cache = dataset_places
    _no_harbor(monkeypatch)

    with pytest.raises(ModuleNotFoundError) as error:
        await resolve_harbor_tasks("my-org/my-dataset")

    assert str(error.value) == (
        f"There is no folder my-org/my-dataset or {cache}/my-org/my-dataset, and downloading "
        "'my-org/my-dataset' as a Harbor dataset needs the harbor package. Pass a folder of "
        "tasks, or install harbor with `uv pip install -e '.[harbor]'`."
    )
