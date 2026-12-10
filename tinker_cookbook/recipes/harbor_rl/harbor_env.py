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
from tinker_cookbook.recipes.harbor_rl.separate_verifier import (
    SeparateHarborReward,
    SeparateVerifierConfig,
    create_agent,
)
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


async def create_task_sandbox(
    task: HarborTask,
    sandbox_factory: SandboxFactory,
    sandbox_timeout: int,
    grader_timeout: int,
    reward_fn: RewardFn | None = None,
) -> tuple[SandboxInterface, RewardFn]:
    separate = SeparateVerifierConfig.from_task_config(task.config)
    if separate is not None:
        if sandbox_factory is not default_sandbox_factory or reward_fn is not None:
            raise ValueError("Separate Harbor verification requires the default Modal runner")
        agent = await create_agent(separate, sandbox_timeout)
        return agent, SeparateHarborReward(agent, separate)

    sandbox = await sandbox_factory(task.task_dir / "environment", sandbox_timeout)
    return sandbox, reward_fn or HarborReward(
        tests_dir=task.task_dir / "tests",
        sandbox=sandbox,
        grader_timeout=grader_timeout,
    )


def load_harbor_tasks(dataset: str) -> list[HarborTask]:
    """Load Harbor tasks from ~/.cache/harbor/tasks/<dataset>/."""
    tasks_dir = HARBOR_CACHE_DIR / dataset
    tasks: list[HarborTask] = []
    for task_dir in sorted(tasks_dir.iterdir()):
        if not task_dir.is_dir():
            continue
        tasks.append(
            HarborTask(
                task_name=task_dir.name,
                instruction=(task_dir / "instruction.md").read_text(),
                task_dir=task_dir,
                config=tomllib.loads((task_dir / "task.toml").read_text()),
            )
        )
    tasks.sort(key=lambda t: t.task_name)
    return tasks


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

        # Create renderer (stateless, shared across envs)
        tokenizer = tokenizer_utils.get_tokenizer(self.model_name)
        renderer_name = self.renderer_name or model_info.get_recommended_renderer_name(
            self.model_name
        )
        renderer = get_renderer(renderer_name, tokenizer)

        envs = []
        for _ in range(self.group_size):
            sandbox, reward_fn = await create_task_sandbox(
                self.task,
                self.sandbox_factory,
                self.sandbox_timeout,
                self.grader_timeout,
                self.reward_fn,
            )
            self._sandboxes.append(sandbox)

            bash_tool = HarborBashTool(sandbox, command_timeout=self.command_timeout)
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
