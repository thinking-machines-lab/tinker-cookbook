"""Standalone evaluation for Harbor tasks.

Evaluate a model on any Harbor dataset, named as on Harbor or given as a local folder of tasks::

    python -m tinker_cookbook.recipes.harbor_rl.eval dataset=terminal-bench/terminal-bench-2
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TypeAlias

import chz
import tinker

from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.display import format_trajectory
from tinker_cookbook.recipes.harbor_rl.harbor_env import (
    DATASET_DOC,
    HarborTask,
    SandboxFactory,
    _initial_messages,
    resolve_harbor_tasks,
    sandbox_factory_for,
)
from tinker_cookbook.recipes.harbor_rl.harbor_tools import HarborBashTool, HarborReward
from tinker_cookbook.recipes.harbor_rl.train import (
    HarborOptions,
    HarborRelayGroupBuilder,
    _check_task_secrets,
    _reject_direct_mode_options,
    _resolve_harbor,
)
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import Renderer
from tinker_cookbook.rl.rollouts import do_single_rollout
from tinker_cookbook.rl.types import Metrics, Trajectory
from tinker_cookbook.sandbox import CloudSandboxBackend
from tinker_cookbook.tool_use import build_agent_tool_env
from tinker_cookbook.utils.git_rev import recipe_user_metadata
from tinker_cookbook.utils.ml_log import dump_config

logger = logging.getLogger(__name__)


@chz.chz
class EvalConfig(HarborOptions):
    """Configuration for Harbor evaluation."""

    model_name: str = "moonshotai/Kimi-K2.6"
    output_path: str = "tinker_cookbook/recipes/harbor_rl/scripts/results"
    max_turns: int = 10
    max_tokens: int = 2048
    temperature: float = 0.0
    sandbox_timeout: int = 3600
    command_timeout: int = 120
    grader_timeout: int = 60
    sandbox_backend: CloudSandboxBackend = "modal"
    max_tasks: int | None = None
    checkpoint_url: str | None = None
    base_url: str | None = None
    renderer_name: str | None = None


@chz.chz
class DatasetEvalConfig(EvalConfig):
    """Command-line configuration for Harbor evaluation on a Harbor dataset."""

    dataset: str = chz.field(doc=f"Tasks to evaluate on. {DATASET_DOC}")


# With harbor_server_url or harbor_hub, Harbor runs the sandboxes and the grader, so the
# evaluation has nowhere to apply these options.
_DIRECT_MODE_OPTIONS = ("sandbox_backend", "sandbox_timeout", "command_timeout", "grader_timeout")


# A finished rollout: its trajectory, its reward and the grader's metrics.
_Rollout: TypeAlias = tuple[Trajectory, float, Metrics]


@dataclass
class TaskResult:
    task_name: str
    reward: float
    reward_details: dict[str, float]
    turns_used: int
    time_seconds: float
    error: str | None = None
    trajectory_str: str | None = None


async def _sandbox_rollout(
    task: HarborTask,
    policy: TinkerTokenCompleter,
    renderer: Renderer,
    sandbox_factory: SandboxFactory,
    config: EvalConfig,
) -> _Rollout:
    """Run the agent loop on the task in a new sandbox and grade it there."""
    sandbox = await sandbox_factory(task.task_dir / "environment", config.sandbox_timeout)
    try:
        bash_tool = HarborBashTool(
            sandbox, command_timeout=config.command_timeout, workdir=task.workdir
        )
        reward_fn = HarborReward(
            tests_dir=task.task_dir / "tests",
            sandbox=sandbox,
            grader_timeout=config.grader_timeout,
        )

        env = build_agent_tool_env(
            renderer=renderer,
            tools=[bash_tool.bash],
            initial_messages=_initial_messages(task, renderer, bash_tool),
            reward_fn=reward_fn,
            max_turns=config.max_turns,
        )

        trajectory = await do_single_rollout(policy, env)
    finally:
        try:
            await sandbox.cleanup()
        except Exception as e:
            logger.warning("Sandbox cleanup failed for %s: %s", task.task_name, e)
    reward = sum(t.reward for t in trajectory.transitions)
    reward_details = trajectory.transitions[-1].metrics if trajectory.transitions else {}
    return trajectory, reward, reward_details


async def _harbor_rollout(group: HarborRelayGroupBuilder, policy: TinkerTokenCompleter) -> _Rollout:
    """Run the group's task as a one-rollout Harbor job, which Harbor grades.

    Harbor reports the reward and no other metrics.
    """
    trajectory_group = await group.run(policy)
    (trajectory,) = trajectory_group.trajectories_G
    (reward,) = trajectory_group.get_total_rewards()
    return trajectory, reward, {}


async def _evaluate(
    task: HarborTask,
    rollout: Callable[[], Awaitable[_Rollout]],
    results_dir: Path,
    lock: asyncio.Lock,
    tokenizer: tokenizer_utils.Tokenizer | None,
) -> TaskResult:
    """Run the task's rollout and write its result to files in results_dir."""
    start = time.monotonic()

    # NB: the rollout creates its sandbox or Harbor job inside the try/except. If that
    # raises (image build OOM, fishbowl timeout, etc.) the exception would
    # otherwise escape to asyncio.gather and cancel every in-flight task.
    try:
        trajectory, reward, reward_details = await rollout()
        elapsed = time.monotonic() - start

        trajectory_str = (
            format_trajectory(trajectory, tokenizer, only_last_transition=True)
            if tokenizer
            else None
        )

        result = TaskResult(
            task_name=task.task_name,
            reward=reward,
            reward_details=reward_details,
            turns_used=len(trajectory.transitions),
            time_seconds=round(elapsed, 1),
            trajectory_str=trajectory_str,
        )
    except Exception as e:
        elapsed = time.monotonic() - start
        logger.error("Task %s failed: %s", task.task_name, e)
        result = TaskResult(
            task_name=task.task_name,
            reward=0.0,
            reward_details={},
            turns_used=0,
            time_seconds=round(elapsed, 1),
            error=str(e),
        )

    # Write results to files immediately
    status = "ERROR" if result.error else ("PASS" if result.reward > 0 else "FAIL")
    summary_line = (
        f"{result.task_name:<40} {result.reward:>7.1f} {result.turns_used:>6} "
        f"{result.time_seconds:>8.1f} {status:>7}\n"
    )

    async with lock:
        with open(results_dir / "asummary.txt", "a") as f:
            f.write(summary_line)

        if result.error:
            with open(results_dir / "aerr.txt", "a") as f:
                f.write(f"{'=' * 60}\n")
                f.write(f"Task: {result.task_name}\n")
                f.write(f"{'=' * 60}\n")
                f.write(f"{result.error}\n\n")

        if result.trajectory_str:
            (results_dir / f"{result.task_name}.txt").write_text(result.trajectory_str)

    return result


async def evaluate_task(
    task: HarborTask,
    policy: TinkerTokenCompleter,
    renderer: Renderer,
    sandbox_factory: SandboxFactory,
    config: EvalConfig,
    results_dir: Path,
    lock: asyncio.Lock,
    tokenizer: tokenizer_utils.Tokenizer | None = None,
) -> TaskResult:
    """Evaluate a single task: create sandbox, run agent loop, grade, cleanup.

    Writes results to files in results_dir as soon as the task completes.
    """
    rollout = partial(_sandbox_rollout, task, policy, renderer, sandbox_factory, config)
    return await _evaluate(task, rollout, results_dir, lock, tokenizer)


async def run_eval(
    config: EvalConfig,
    tasks: list[HarborTask],
    sandbox_factory: SandboxFactory | None = None,
) -> list[TaskResult]:
    """Run evaluation on a list of Harbor tasks, one rollout per task.

    With ``harbor_server_url`` or ``harbor_hub``, each task runs as a Harbor job that samples
    from the model through the relay and is graded by Harbor. Without either, each task
    runs in a sandbox created by ``sandbox_factory``.

    Results are written to files in <output_path>/<timestamp>/ as each task completes.

    Args:
        config: Evaluation configuration.
        tasks: List of HarborTask to evaluate.
        sandbox_factory: Factory for creating sandboxes. Defaults to the one for
            ``config.sandbox_backend``.

    Returns:
        List of per-task results.
    """
    if config.max_tasks is not None:
        tasks = random.sample(tasks, min(config.max_tasks, len(tasks)))

    renderer_name = config.renderer_name or model_info.get_recommended_renderer_name(
        config.model_name
    )
    harbor_server_url, harbor_organization_id = await _resolve_harbor(config, tasks)
    groups: list[HarborRelayGroupBuilder] = []
    if harbor_server_url:
        _reject_direct_mode_options(config, EvalConfig(), _DIRECT_MODE_OPTIONS, sandbox_factory)
        groups = [
            HarborRelayGroupBuilder(
                task=task,
                model_name=config.model_name,
                renderer_name=renderer_name,
                max_turns=config.max_turns,
                group_size=1,
                harbor_server_url=harbor_server_url,
                harbor_environment=config.harbor_environment,
                harbor_agent=config.harbor_agent,
                harbor_hub=config.harbor_hub,
                harbor_organization_id=harbor_organization_id,
            )
            for task in tasks
        ]
        if config.harbor_hub:
            await _check_task_secrets(groups, config.harbor_organization)

    results_dir = Path(config.output_path) / datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results dir: {results_dir}")

    config_dict = dump_config(config)
    (results_dir / "config.json").write_text(json.dumps(config_dict, indent=2))

    lock = asyncio.Lock()

    service_client = tinker.ServiceClient(
        base_url=config.base_url,
        user_metadata=recipe_user_metadata("eval_harbor_rl"),
    )
    sampling_client = await service_client.create_sampling_client(
        model_path=config.checkpoint_url, base_model=config.model_name
    )

    tokenizer = tokenizer_utils.get_tokenizer(config.model_name)

    policy = TinkerTokenCompleter(
        sampling_client=sampling_client,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
    )

    logger.info("Starting evaluation of %d tasks", len(tasks))

    rollouts: list[Callable[[], Awaitable[_Rollout]]]
    if harbor_server_url:
        rollouts = [partial(_harbor_rollout, group, policy) for group in groups]
    else:
        renderer = get_renderer(renderer_name, tokenizer)
        rollouts = [
            partial(
                _sandbox_rollout,
                task,
                policy,
                renderer,
                sandbox_factory or sandbox_factory_for(config.sandbox_backend),
                config,
            )
            for task in tasks
        ]
    return list(
        await asyncio.gather(
            *[
                _evaluate(task, rollout, results_dir, lock, tokenizer)
                for task, rollout in zip(tasks, rollouts, strict=True)
            ]
        )
    )


def print_summary(name: str, results: list[TaskResult]) -> None:
    """Print how many of the evaluated tasks passed, failed and errored."""
    total = len(results)
    passed = sum(1 for result in results if result.error is None and result.reward > 0)
    errored = sum(1 for result in results if result.error is not None)
    failed = total - passed - errored
    pass_rate = passed / total if total else 0.0
    summary = (
        f"{name}: total={total} pass={passed} fail={failed} "
        f"error={errored} pass_rate={pass_rate:.1%}"
    )
    print(summary)


async def eval_on_dataset(config: DatasetEvalConfig) -> list[TaskResult]:
    """Evaluate on the tasks of ``config.dataset`` and print a summary of the results."""
    results = await run_eval(config, await resolve_harbor_tasks(config.dataset))
    print_summary(config.dataset, results)
    return results


if __name__ == "__main__":
    asyncio.run(eval_on_dataset(chz.entrypoint(DatasetEvalConfig)))
