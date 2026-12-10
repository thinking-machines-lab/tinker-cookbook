"""Harbor environment, dataset, and dataset builder for RL training."""

from __future__ import annotations

import logging
import random
import tomllib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chz

from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.recipes.harbor_rl.harbor_tools import HarborBashTool, HarborReward
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import Message, Renderer
from tinker_cookbook.rl.types import (
    Env,
    EnvGroupBuilder,
    RLDataset,
    RLDatasetBuilder,
    RolloutLoop,
)
from tinker_cookbook.sandbox import SandboxInterface
from tinker_cookbook.tool_use import build_agent_tool_env
from tinker_cookbook.tool_use.agent_tool_message_env import RewardFn

logger = logging.getLogger(__name__)

HARBOR_CACHE_DIR = Path.home() / ".cache" / "harbor" / "tasks"
# Help text of the dataset options of the training and evaluation commands.
DATASET_DOC = (
    "A folder of Harbor tasks (a path, or a folder name under ~/.cache/harbor/tasks/), or "
    "the name of a Harbor dataset to download, such as terminal-bench/terminal-bench-2."
)
HARBOR_SYSTEM_PROMPT = (
    "You are a skilled software engineer working in a sandboxed environment. "
    "You have access to a bash tool to execute commands. "
    "Complete the task described by the user."
)

SandboxFactory = Callable[[Path, int], Awaitable[SandboxInterface]]


async def default_sandbox_factory(env_dir: Path, timeout: int) -> SandboxInterface:
    """Create a Modal sandbox from a task environment directory.

    Args:
        env_dir: Path to the task's environment/ directory (must contain a Dockerfile).
        timeout: Sandbox lifetime in seconds.
    """
    import modal

    from tinker_cookbook.sandbox.modal_sandbox import ModalSandbox

    dockerfile_path = env_dir / "Dockerfile"
    image = modal.Image.from_dockerfile(path=str(dockerfile_path), context_dir=str(env_dir))
    return await ModalSandbox.create(image=image, timeout=timeout)


@dataclass(frozen=True)
class HarborTask:
    """A single Harbor terminal-bench task."""

    task_name: str
    instruction: str
    task_dir: Path  # Convention: environment/Dockerfile, tests/test.sh
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, str]:
        """How a logged run config records the task.

        The instruction and task.toml stay on disk in ``task_dir``; a few hundred of them
        would add megabytes to config.json.
        """
        return {"task_name": self.task_name, "task_dir": str(self.task_dir)}


def _dataset_folder(dataset: str) -> Path | None:
    """The local folder that ``dataset`` names, or None when there is none."""
    for folder in (Path(dataset).expanduser(), HARBOR_CACHE_DIR / dataset):
        if folder.is_dir():
            return folder
    return None


def _no_dataset_folder(dataset: str) -> str:
    return f"There is no folder {Path(dataset).expanduser()} or {HARBOR_CACHE_DIR / dataset}"


def _load_task(task_dir: Path, task_name: str) -> HarborTask:
    return HarborTask(
        task_name=task_name,
        instruction=(task_dir / "instruction.md").read_text(),
        task_dir=task_dir,
        config=tomllib.loads((task_dir / "task.toml").read_text()),
    )


def load_harbor_tasks(dataset: str) -> list[HarborTask]:
    """Load the Harbor tasks in a dataset folder, one task per subfolder.

    ``dataset`` is a path to the folder, or a folder name under ~/.cache/harbor/tasks/.
    :func:`resolve_harbor_tasks` also takes the name of a Harbor dataset to download.
    """
    folder = _dataset_folder(dataset)
    if folder is None:
        raise FileNotFoundError(f"{_no_dataset_folder(dataset)}.")
    tasks = [
        _load_task(task_dir, task_dir.name) for task_dir in folder.iterdir() if task_dir.is_dir()
    ]
    return sorted(tasks, key=lambda task: task.task_name)


async def resolve_harbor_tasks(dataset: str) -> list[HarborTask]:
    """Load the Harbor tasks of ``dataset``, downloading it when it is not a local folder.

    A folder is found as in :func:`load_harbor_tasks`. Any other ``dataset`` is the name
    of a Harbor dataset: ``org/name`` on Harbor Hub, such as
    ``terminal-bench/terminal-bench-2``, or ``name@version`` in the Harbor registry, such
    as ``terminal-bench@2.0``. Harbor downloads the tasks into its cache, so a later call
    for the same dataset downloads nothing. Harbor Hub is asked with ``HARBOR_API_KEY``
    when that is set, and with the Harbor login otherwise.
    """
    if _dataset_folder(dataset) is not None:
        return load_harbor_tasks(dataset)
    try:
        from harbor.registry.client.factory import (  # pyright: ignore[reportMissingImports]
            RegistryClientFactory,
        )
        from harbor.registry.client.package import (  # pyright: ignore[reportMissingImports]
            PackageDatasetClient,
        )
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"{_no_dataset_folder(dataset)}, and downloading {dataset!r} as a Harbor dataset "
            "needs the harbor package. Pass a folder of tasks, or install harbor with "
            "`uv pip install -e '.[harbor]'`."
        ) from error

    client = PackageDatasetClient() if "/" in dataset else RegistryClientFactory.create()
    # The commands load their tasks before they set up logging.
    print(
        f"Loading Harbor dataset {dataset}, which downloads its tasks on first use",
        flush=True,
    )
    try:
        items = await client.download_dataset(dataset)
    except ValueError as error:
        raise ValueError(
            f"{_no_dataset_folder(dataset)}, and Harbor has no dataset {dataset!r}: {error}"
        ) from error
    # Harbor caches a Hub task in a folder named after its content hash, so the task's
    # name comes from its ID, which is org/name for a Hub task.
    tasks = [_load_task(item.downloaded_path, item.id.get_name().split("/")[-1]) for item in items]
    return sorted(tasks, key=lambda task: task.task_name)


def hold_out_eval_tasks(
    tasks: list[HarborTask], num_eval_tasks: int
) -> tuple[list[HarborTask], list[HarborTask]]:
    """Split ``tasks`` into ``(train_tasks, eval_tasks)``, holding out ``num_eval_tasks``.

    The held-out tasks are a random draw with a fixed seed, so every run over the same
    tasks evaluates on the same ones, whatever its training seed. Both lists keep the
    order of ``tasks``.

    Raises:
        ValueError: If ``num_eval_tasks`` is negative or leaves no task to train on.
    """
    if num_eval_tasks < 0 or (num_eval_tasks > 0 and num_eval_tasks >= len(tasks)):
        raise ValueError(
            "num_eval_tasks must be at least 0 and smaller than the number of tasks "
            f"({len(tasks)}), so that some tasks are left to train on; got {num_eval_tasks}"
        )
    held_out = set(random.Random(0).sample(range(len(tasks)), num_eval_tasks))
    train_tasks = [task for i, task in enumerate(tasks) if i not in held_out]
    eval_tasks = [task for i, task in enumerate(tasks) if i in held_out]
    return train_tasks, eval_tasks


def shuffled_tasks(tasks: list[HarborTask], seed: int) -> list[HarborTask]:
    """Return a copy of ``tasks`` in a random order fixed by ``seed``."""
    return random.Random(seed).sample(tasks, len(tasks))


def _initial_messages(
    task: HarborTask,
    renderer: Renderer,
    bash_tool: HarborBashTool,
) -> list[Message]:
    """Build initial messages with tool schemas and task instruction."""
    tool_schemas = [bash_tool.bash.to_spec()]
    prefix = renderer.create_conversation_prefix_with_tools(
        tools=tool_schemas,
        system_prompt=HARBOR_SYSTEM_PROMPT,
    )
    return prefix + [{"role": "user", "content": task.instruction}]


class HarborEnvGroupBuilder(EnvGroupBuilder):
    """EnvGroupBuilder that creates Harbor environments with Modal sandboxes."""

    def __init__(
        self,
        task: HarborTask,
        model_name: str,
        renderer_name: str | None,
        max_turns: int,
        group_size: int,
        sandbox_timeout: int = 600,
        command_timeout: int = 120,
        grader_timeout: int = 60,
        max_trajectory_tokens: int = 32 * 1024,
        max_generation_tokens: int | None = None,
        context_overflow_reward: float = -0.1,
        sandbox_factory: SandboxFactory | None = None,
        reward_fn: RewardFn | None = None,
    ):
        self.task = task
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.max_turns = max_turns
        self.group_size = group_size
        self.sandbox_timeout = sandbox_timeout
        self.command_timeout = command_timeout
        self.grader_timeout = grader_timeout
        self.max_trajectory_tokens = max_trajectory_tokens
        self.max_generation_tokens = max_generation_tokens
        self.context_overflow_reward = context_overflow_reward
        self.sandbox_factory = (
            sandbox_factory if sandbox_factory is not None else default_sandbox_factory
        )
        self.reward_fn = reward_fn
        self._sandboxes: list[SandboxInterface] = []

    async def make_envs(self) -> Sequence[Env]:
        self._sandboxes = []

        env_dir = self.task.task_dir / "environment"

        # Create renderer (stateless, shared across envs)
        tokenizer = tokenizer_utils.get_tokenizer(self.model_name)
        renderer_name = self.renderer_name or model_info.get_recommended_renderer_name(
            self.model_name
        )
        renderer = get_renderer(renderer_name, tokenizer)

        tests_dir = self.task.task_dir / "tests"

        envs = []
        for _ in range(self.group_size):
            sandbox = await self.sandbox_factory(env_dir, self.sandbox_timeout)
            self._sandboxes.append(sandbox)

            bash_tool = HarborBashTool(sandbox, command_timeout=self.command_timeout)
            reward_fn = self.reward_fn or HarborReward(
                tests_dir=tests_dir,
                sandbox=sandbox,
                grader_timeout=self.grader_timeout,
            )
            envs.append(
                build_agent_tool_env(
                    renderer=renderer,
                    tools=[bash_tool.bash],
                    initial_messages=_initial_messages(self.task, renderer, bash_tool),
                    reward_fn=reward_fn,
                    max_turns=self.max_turns,
                    max_trajectory_tokens=self.max_trajectory_tokens,
                    max_generation_tokens=self.max_generation_tokens,
                    context_overflow_reward=self.context_overflow_reward,
                )
            )
        return envs

    async def cleanup(self) -> None:
        for sandbox in self._sandboxes:
            try:
                await sandbox.cleanup()
            except Exception as e:
                logger.warning("Sandbox cleanup failed: %s", e)
        self._sandboxes.clear()

    def logging_tags(self) -> list[str]:
        return ["harbor"]


class HarborDataset(RLDataset):
    """Dataset that produces batches of Harbor rollout groups."""

    def __init__(
        self,
        env_group_builders: Sequence[RolloutLoop],
        batch_size: int,
    ):
        self.env_group_builders = env_group_builders
        self.batch_size = batch_size

    def get_batch(self, index: int) -> Sequence[RolloutLoop]:
        start = index * self.batch_size
        end = start + self.batch_size
        return self.env_group_builders[start:end]

    def __len__(self) -> int:
        return (len(self.env_group_builders) + self.batch_size - 1) // self.batch_size


@chz.chz
class HarborDatasetBuilder(RLDatasetBuilder):
    """Build an RL dataset over Harbor tasks.

    Training batches take ``tasks`` in a random order fixed by ``seed``. With
    ``eval_tasks``, the second dataset rolls out each of them once, in the order given;
    without, there is no eval dataset.
    """

    tasks: list[HarborTask]
    batch_size: int
    group_size: int
    model_name: str
    eval_tasks: list[HarborTask] | None = None
    seed: int = 0
    renderer_name: str | None = None
    max_turns: int = 10
    sandbox_timeout: int = 600
    command_timeout: int = 120
    grader_timeout: int = 60
    max_trajectory_tokens: int = 32 * 1024
    max_generation_tokens: int | None = None
    context_overflow_reward: float = -0.1
    sandbox_factory: SandboxFactory | None = None
    reward_fn: RewardFn | None = None

    def _make_env_group_builders(
        self, tasks: list[HarborTask], group_size: int
    ) -> list[HarborEnvGroupBuilder]:
        return [
            HarborEnvGroupBuilder(
                task=task,
                model_name=self.model_name,
                renderer_name=self.renderer_name,
                max_turns=self.max_turns,
                group_size=group_size,
                sandbox_timeout=self.sandbox_timeout,
                command_timeout=self.command_timeout,
                grader_timeout=self.grader_timeout,
                max_trajectory_tokens=self.max_trajectory_tokens,
                max_generation_tokens=self.max_generation_tokens,
                context_overflow_reward=self.context_overflow_reward,
                sandbox_factory=self.sandbox_factory,
                reward_fn=self.reward_fn,
            )
            for task in tasks
        ]

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        train_dataset = HarborDataset(
            env_group_builders=self._make_env_group_builders(
                shuffled_tasks(self.tasks, self.seed), self.group_size
            ),
            batch_size=self.batch_size,
        )
        if not self.eval_tasks:
            return train_dataset, None
        eval_dataset = HarborDataset(
            env_group_builders=self._make_env_group_builders(self.eval_tasks, group_size=1),
            batch_size=self.batch_size,
        )
        return train_dataset, eval_dataset
