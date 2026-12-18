"""CLI entry point for Harbor RL training.

Train on any Harbor dataset, named as on Harbor or given as a local folder of tasks::

    python -m tinker_cookbook.recipes.harbor_rl.train dataset=terminal-bench/terminal-bench-2
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import UUID

import chz
from typing_extensions import override

from tinker_cookbook import cli_utils, model_info
from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.recipes.harbor_rl.harbor_env import (
    DATASET_DOC,
    HarborDataset,
    HarborDatasetBuilder,
    HarborTask,
    SandboxFactory,
    hold_out_eval_tasks,
    resolve_harbor_tasks,
    sandbox_factory_for,
    shuffled_tasks,
)
from tinker_cookbook.recipes.harbor_rl.hub import HARBOR_HUB_URL, HarborHub, hub_api_key
from tinker_cookbook.recipes.harbor_rl.relay import (
    IncompleteRolloutError,
    RelayKey,
    RelaySession,
    relay_pool,
)
from tinker_cookbook.rl.train import AsyncConfig, Config, main
from tinker_cookbook.rl.types import (
    RLDataset,
    RLDatasetBuilder,
    RolloutLoop,
    Trajectory,
    TrajectoryGroup,
)
from tinker_cookbook.sandbox import CloudSandboxBackend

if TYPE_CHECKING:
    from harbor import AsyncHarbor  # pyright: ignore[reportMissingImports]
    from harbor.server.models import RolloutSummary  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)

# Tasks per Harbor Hub secrets preflight call.
_PREFLIGHT_TASKS = 100
# Share of a group's rollouts that must finish for the rest to be trained on, the default
# of tinker_cookbook.rl.rollout_strategy.MinViableGroup.
_MIN_GROUP_FRACTION = 0.75
# Seconds to wait before each new attempt at rollouts that ended before their first model
# turn. Together with the attempts they outlast a few minutes of a package registry or
# sandbox outage.
_RERUN_DELAYS = (30, 60, 120)


@chz.chz
class HarborOptions:
    """Options that choose where rollouts run, shared by training and evaluation.

    With neither harbor_server_url nor harbor_hub, this process creates the sandboxes.
    """

    harbor_server_url: str | None = None
    # Run rollouts on Harbor Hub instead of your own Harbor server. Needs HARBOR_API_KEY;
    # harbor_server_url then defaults to the Harbor Hub API.
    harbor_hub: bool = False
    # Harbor Hub organization that owns the jobs, by name. Defaults to your personal
    # workspace.
    harbor_organization: str | None = None
    # Harbor environment type that jobs submitted to harbor_server_url run in.
    harbor_environment: str = "modal"
    # Harbor agent that runs each rollout of those jobs.
    harbor_agent: str = "pi"


@chz.chz
class CLIConfig(HarborOptions):
    """Command-line configuration for Harbor RL training."""

    # Model configuration
    model_name: str = "moonshotai/Kimi-K2.6"
    lora_rank: int = 32
    renderer_name: str | None = None
    load_checkpoint_path: str | None = None
    max_tokens: int = 8192
    temperature: float = 1.0

    # Environment configuration
    max_turns: int = 10
    sandbox_timeout: int = 3600
    command_timeout: int = 120
    grader_timeout: int = 60
    sandbox_backend: CloudSandboxBackend = "modal"
    max_trajectory_tokens: int = 32 * 1024
    max_generation_tokens: int | None = None
    context_overflow_reward: float = -0.1

    # Training hyperparameters
    group_size: int = 4
    groups_per_batch: int = 8
    learning_rate: float = 1e-5
    kl_penalty_coef: float = 0.0
    num_substeps: int = 1
    seed: int = 0  # Random seed for shuffling the training tasks

    # Logging / eval / checkpoints
    log_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    # Display name for the Tinker session; defaults to wandb_name, or the
    # generated run name when wandb_name is unset.
    session_name: str | None = None
    eval_every: int = 5
    save_every: int = 5

    # Service configuration
    base_url: str | None = None
    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"

    # Setting this enables async training; see AsyncConfig.sampling_steps_ahead.
    sampling_steps_ahead: int | None = None
    # Deprecated; use sampling_steps_ahead.
    max_steps_off_policy: int | None = None

    max_steps: int | None = None


@chz.chz
class DatasetCLIConfig(CLIConfig):
    """Command-line configuration for Harbor RL training on a Harbor dataset."""

    dataset: str = chz.field(doc=f"Tasks to train on. {DATASET_DOC}")
    eval_dataset: str | None = chz.field(
        default=None,
        doc="Tasks evaluated every eval_every steps, named like dataset. Cannot be set "
        "together with num_eval_tasks.",
    )
    num_eval_tasks: int = chz.field(
        default=0,
        doc="Tasks of dataset held out of training and evaluated every eval_every steps.",
    )


# With harbor_server_url or harbor_hub, Harbor runs the sandboxes, the agent's tools
# and context, and the grader, so the training loop has nowhere to apply these options.
_DIRECT_MODE_OPTIONS = (
    "sandbox_backend",
    "sandbox_timeout",
    "command_timeout",
    "grader_timeout",
    "max_trajectory_tokens",
    "max_generation_tokens",
    "context_overflow_reward",
)


def _reject_direct_mode_options(
    config: HarborOptions,
    defaults: HarborOptions,
    options: Sequence[str],
    sandbox_factory: SandboxFactory | None,
) -> None:
    """Raise if ``config`` changes any of ``options`` from ``defaults`` or has a sandbox factory."""
    unsupported = [name for name in options if getattr(config, name) != getattr(defaults, name)]
    if sandbox_factory is not None:
        unsupported.append("sandbox_factory")
    if unsupported:
        raise ValueError(
            f"{', '.join(unsupported)} cannot be set together with harbor_server_url or "
            "harbor_hub: Harbor runs the sandboxes, tools and grading. Remove these options, "
            "or unset both to run the sandboxes from this process."
        )


async def _resolve_harbor(
    options: HarborOptions, tasks: list[HarborTask]
) -> tuple[str | None, str | None]:
    """Check the Harbor options and return where the rollouts of ``tasks`` run.

    Returns the Harbor server URL, None when this process creates the sandboxes, and the ID
    of the Harbor Hub organization that owns the jobs, None for the personal workspace.
    """
    defaults = HarborOptions()
    if options.harbor_organization and not options.harbor_hub:
        raise ValueError("harbor_organization only applies together with harbor_hub.")
    if options.harbor_hub:
        hub_api_key()
        if options.harbor_environment != defaults.harbor_environment:
            raise ValueError(
                "harbor_environment cannot be set together with harbor_hub: Harbor Hub "
                "chooses the sandbox for each rollout."
            )
        for task in tasks:
            _registry_name(task)
        harbor_server_url = options.harbor_server_url or HARBOR_HUB_URL
        if not options.harbor_organization:
            return harbor_server_url, None
        async with HarborHub(harbor_server_url) as hub:
            return harbor_server_url, await _organization_id(hub, options.harbor_organization)
    if options.harbor_server_url:
        return options.harbor_server_url, None
    if options.harbor_environment != defaults.harbor_environment:
        raise ValueError(
            "harbor_environment only applies together with harbor_server_url. Without a "
            "Harbor server, set sandbox_backend or pass a sandbox_factory to change the "
            "sandbox backend."
        )
    if options.harbor_agent != defaults.harbor_agent:
        raise ValueError(
            "harbor_agent only applies together with harbor_server_url or harbor_hub. "
            "Without Harbor, this process runs its own agent loop."
        )
    return None, None


async def cli_main(
    cli_config: CLIConfig,
    tasks: list[HarborTask],
    sandbox_factory: SandboxFactory | None = None,
    eval_tasks: list[HarborTask] | None = None,
) -> None:
    """Train on ``tasks`` and, every ``eval_every`` steps, evaluate on ``eval_tasks``.

    Without ``eval_tasks`` the run has no periodic evaluation.
    """
    renderer_name = cli_config.renderer_name or model_info.get_recommended_renderer_name(
        cli_config.model_name
    )

    model_tag = cli_config.model_name.replace("/", "-")
    run_name = (
        f"harbor-{model_tag}-{cli_config.lora_rank}rank-"
        f"{cli_config.learning_rate}lr-{cli_config.group_size}group-"
        f"{cli_config.groups_per_batch}batch-"
        f"{datetime.now().strftime('%Y-%m-%d-%H-%M')}"
    )

    log_path = cli_config.log_path or cli_utils.runs_path("harbor_rl", run_name)
    wandb_name = cli_config.wandb_name or run_name
    max_generation_tokens = (
        cli_config.max_generation_tokens
        if cli_config.max_generation_tokens is not None
        else cli_config.max_tokens
    )

    all_tasks = [*tasks, *(eval_tasks or [])]
    harbor_server_url, harbor_organization_id = await _resolve_harbor(cli_config, all_tasks)

    dataset_builder: RLDatasetBuilder
    if harbor_server_url:
        _reject_direct_mode_options(cli_config, CLIConfig(), _DIRECT_MODE_OPTIONS, sandbox_factory)
        relay_dataset_builder = HarborRelayDatasetBuilder(
            tasks=tasks,
            eval_tasks=eval_tasks,
            seed=cli_config.seed,
            batch_size=cli_config.groups_per_batch,
            group_size=cli_config.group_size,
            model_name=cli_config.model_name,
            harbor_server_url=harbor_server_url,
            harbor_hub=cli_config.harbor_hub,
            harbor_organization_id=harbor_organization_id,
            harbor_environment=cli_config.harbor_environment,
            harbor_agent=cli_config.harbor_agent,
            renderer_name=renderer_name,
            max_turns=cli_config.max_turns,
        )
        if cli_config.harbor_hub:
            await _check_task_secrets(
                relay_dataset_builder._make_group_builders(all_tasks, cli_config.group_size),
                cli_config.harbor_organization,
            )
        dataset_builder = relay_dataset_builder
    else:
        if sandbox_factory is None:
            sandbox_factory = sandbox_factory_for(cli_config.sandbox_backend)
        dataset_builder = HarborDatasetBuilder(
            tasks=tasks,
            eval_tasks=eval_tasks,
            seed=cli_config.seed,
            batch_size=cli_config.groups_per_batch,
            group_size=cli_config.group_size,
            model_name=cli_config.model_name,
            renderer_name=renderer_name,
            max_turns=cli_config.max_turns,
            sandbox_timeout=cli_config.sandbox_timeout,
            command_timeout=cli_config.command_timeout,
            grader_timeout=cli_config.grader_timeout,
            max_trajectory_tokens=cli_config.max_trajectory_tokens,
            max_generation_tokens=max_generation_tokens,
            context_overflow_reward=cli_config.context_overflow_reward,
            sandbox_factory=sandbox_factory,
        )

    config = Config(
        learning_rate=cli_config.learning_rate,
        dataset_builder=dataset_builder,
        model_name=cli_config.model_name,
        recipe_name="recipe_harbor_rl",
        lora_rank=cli_config.lora_rank,
        max_tokens=cli_config.max_tokens,
        temperature=cli_config.temperature,
        wandb_project=cli_config.wandb_project,
        wandb_name=wandb_name,
        session_name=cli_config.session_name or wandb_name,
        log_path=log_path,
        base_url=cli_config.base_url,
        load_checkpoint_path=cli_config.load_checkpoint_path,
        kl_penalty_coef=cli_config.kl_penalty_coef,
        num_substeps=cli_config.num_substeps,
        eval_every=cli_config.eval_every,
        save_every=cli_config.save_every,
        async_config=AsyncConfig(
            sampling_steps_ahead=cli_config.sampling_steps_ahead,
            max_steps_off_policy=cli_config.max_steps_off_policy,
            groups_per_batch=cli_config.groups_per_batch,
        )
        if cli_config.sampling_steps_ahead is not None
        or cli_config.max_steps_off_policy is not None
        else None,
        max_steps=cli_config.max_steps,
    )

    cli_utils.check_log_dir(log_path, behavior_if_exists=cli_config.behavior_if_log_dir_exists)

    if not harbor_server_url:
        await main(config)
    else:
        from tinker_cookbook.capture.store import capture_to_store

        with capture_to_store(run_name, data_dir=Path(log_path) / "capture"):
            await main(config)


async def train_on_dataset(cli_config: DatasetCLIConfig) -> None:
    """Train on the tasks of ``cli_config.dataset``.

    The run evaluates on the tasks of ``eval_dataset``, or on ``num_eval_tasks`` tasks
    held out of ``dataset``.
    """
    if cli_config.eval_dataset is not None and cli_config.num_eval_tasks != 0:
        raise ValueError(
            "eval_dataset and num_eval_tasks both choose the tasks to evaluate on; set only "
            f"one of them. Got eval_dataset={cli_config.eval_dataset!r} and "
            f"num_eval_tasks={cli_config.num_eval_tasks}."
        )
    tasks = await resolve_harbor_tasks(cli_config.dataset)
    if cli_config.eval_dataset is not None:
        train_tasks, eval_tasks = tasks, await resolve_harbor_tasks(cli_config.eval_dataset)
    else:
        train_tasks, eval_tasks = hold_out_eval_tasks(tasks, cli_config.num_eval_tasks)
    await cli_main(cli_config, train_tasks, eval_tasks=eval_tasks)


@dataclass(frozen=True)
class HarborRelayGroupBuilder(RolloutLoop):
    """Run one task's rollout group as a Harbor server job that samples through the relay."""

    task: HarborTask
    model_name: str
    renderer_name: str | None
    max_turns: int
    group_size: int
    harbor_server_url: str
    harbor_environment: str = "modal"
    harbor_agent: str = "pi"
    harbor_hub: bool = False
    harbor_organization_id: str | None = None

    @override
    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        policy = cast(TinkerTokenCompleter, policy)
        key = RelayKey(
            sampling_client=policy.sampling_client,
            max_tokens=policy.max_tokens,
            temperature=policy.temperature,
            harbor_server_url=self.harbor_server_url,
            model_name=self.model_name,
            renderer_name=self.renderer_name
            or model_info.get_recommended_renderer_name(self.model_name),
            harbor_hub=self.harbor_hub,
        )
        async with (
            relay_pool().acquire(key) as session,
            _harbor_client(self) as client,
        ):
            rollouts: list[tuple[Trajectory, float]] = []
            rerun_delays = iter(_RERUN_DELAYS)
            n_rollouts = self.group_size
            while True:
                summaries = await _run_job(client, session, self, n_rollouts)
                n_rollouts = 0
                try:
                    for summary in summaries:
                        sampled = bool(session.turns.get(str(summary.id)))
                        try:
                            rollouts.append(session.finish_rollout(summary))
                        except IncompleteRolloutError as error:
                            if sampled:
                                logger.warning("Task %s: skipping %s", self.task.task_name, error)
                            else:
                                # The policy never acted in it, so a new rollout takes its
                                # place without favoring the rollouts that go well.
                                n_rollouts += 1
                                logger.warning("Task %s: %s", self.task.task_name, error)
                finally:
                    # The session outlives this group, so no rollout may leave turns behind.
                    session.discard_rollouts(summaries)
                delay = next(rerun_delays, None)
                if n_rollouts == 0 or delay is None:
                    break
                logger.warning(
                    "Task %s: %d rollouts ended before their first model turn; running them "
                    "again in %d seconds",
                    self.task.task_name,
                    n_rollouts,
                    delay,
                )
                await session.wait(delay)
            floor = math.ceil(_MIN_GROUP_FRACTION * self.group_size)
            if len(rollouts) < floor:
                raise AllTrajectoriesFailedError(
                    f"Only {len(rollouts)}/{self.group_size} rollouts of task "
                    f"{self.task.task_name} finished, below the minimum viable group size "
                    f"{floor}; dropping the group"
                )
            return TrajectoryGroup(
                [trajectory for trajectory, _ in rollouts],
                final_rewards_G=[reward for _, reward in rollouts],
                metrics_G=[{} for _ in rollouts],
            )

    @override
    def logging_tags(self) -> list[str]:
        return ["harbor"]


@chz.chz
class HarborRelayDatasetBuilder(RLDatasetBuilder):
    """Build an RL dataset whose rollout groups run as Harbor server jobs.

    Training batches take ``tasks`` in a random order fixed by ``seed``. With
    ``eval_tasks``, the second dataset runs each of them as a one-rollout job, in the
    order given; without, there is no eval dataset.
    """

    tasks: list[HarborTask]
    batch_size: int
    group_size: int
    model_name: str
    harbor_server_url: str
    eval_tasks: list[HarborTask] | None = None
    seed: int = 0
    harbor_environment: str = "modal"
    harbor_agent: str = "pi"
    harbor_hub: bool = False
    harbor_organization_id: str | None = None
    renderer_name: str | None = None
    max_turns: int = 10

    def _make_group_builders(
        self, tasks: list[HarborTask], group_size: int
    ) -> list[HarborRelayGroupBuilder]:
        return [
            HarborRelayGroupBuilder(
                task=task,
                model_name=self.model_name,
                renderer_name=self.renderer_name,
                max_turns=self.max_turns,
                group_size=group_size,
                harbor_server_url=self.harbor_server_url,
                harbor_environment=self.harbor_environment,
                harbor_agent=self.harbor_agent,
                harbor_hub=self.harbor_hub,
                harbor_organization_id=self.harbor_organization_id,
            )
            for task in tasks
        ]

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        train_dataset = HarborDataset(
            self._make_group_builders(shuffled_tasks(self.tasks, self.seed), self.group_size),
            self.batch_size,
        )
        if not self.eval_tasks:
            return train_dataset, None
        eval_dataset = HarborDataset(
            self._make_group_builders(self.eval_tasks, group_size=1), self.batch_size
        )
        return train_dataset, eval_dataset


def _registry_name(task: HarborTask) -> str:
    """Return the name Harbor Hub knows a downloaded task by.

    The download folder is the dataset's name, which need not be the organization the
    task is published under, so the name has to come from the task itself.
    """
    name = task.config.get("task", {}).get("name")
    if not name:
        raise ValueError(
            f"harbor_hub needs the registry name of task {task.task_name!r}, but "
            f"{task.task_dir / 'task.toml'} has no [task] name. Download the dataset by its "
            "Harbor Hub name, for example "
            "`harbor download terminal-bench/terminal-bench-2`."
        )
    return name


async def _organization_id(hub: HarborHub, name: str) -> str:
    organization = await hub.organizations.get(name)
    if organization.viewer_role is None:
        raise ValueError(
            f"harbor_organization: your Harbor Hub account is not a member of {name!r}."
        )
    return organization.id


def _harbor_client(group: HarborRelayGroupBuilder) -> AsyncHarbor:
    if group.harbor_hub:
        # HarborHub has the AsyncHarbor calls that _run_job and _list_rollouts make.
        return cast(
            "AsyncHarbor",
            HarborHub(group.harbor_server_url, organization_id=group.harbor_organization_id),
        )
    from harbor import AsyncHarbor  # pyright: ignore[reportMissingImports]

    return AsyncHarbor(base_url=group.harbor_server_url)


async def _check_task_secrets(
    groups: Sequence[HarborRelayGroupBuilder], organization: str | None
) -> None:
    """Stop before any rollout if Harbor Hub lacks a secret that a task or its grader needs.

    Without the secret every rollout of that task fails in its sandbox. ``groups`` hold the
    tasks of the run. ``organization`` is the name of the organization the jobs run in, or
    None for the personal workspace.
    """
    missing: dict[str, str] = {}
    reserved: dict[str, str] = {}
    for start in range(0, len(groups), _PREFLIGHT_TASKS):
        batch = groups[start : start + _PREFLIGHT_TASKS]
        group = batch[0]
        names = [{"name": _registry_name(member.task)} for member in batch]
        async with HarborHub(
            group.harbor_server_url, organization_id=group.harbor_organization_id
        ) as hub:
            preflight = await hub.secrets.preflight({**_job_config(group), "tasks": names})
        for requirement in preflight.task_requirements:
            if requirement.configured and requirement.supplyable:
                continue
            example = "".join(f" (needed by {task})" for task in requirement.sample_tasks[:1])
            unmet = missing if requirement.supplyable else reserved
            unmet.setdefault(requirement.env_var, example)
    problems = []
    if missing:
        add_secret = "harbor hub secrets add <NAME>" + (
            f" --org {organization}" if organization else ""
        )
        problems.append(
            f"Harbor Hub has no secret for {_listed(missing)}. Add each one with "
            f"`{add_secret}`, then start the run again."
        )
    if reserved:
        problems.append(f"Harbor Hub cannot give tasks {_listed(reserved)}: the name is reserved.")
    if problems:
        raise ValueError(" ".join(problems))


def _listed(examples: dict[str, str]) -> str:
    return ", ".join(f"{env_var}{example}" for env_var, example in examples.items())


def _job_config(group: HarborRelayGroupBuilder) -> dict[str, object]:
    config: dict[str, object] = {
        "tasks": [{"path": str(group.task.task_dir.resolve())}],
        "agents": [
            {
                "name": group.harbor_agent,
                "model_name": group.model_name,
                # pi has no default API format for a relayed endpoint.
                "model_api_format": "anthropic_messages",
                "skip_model_parsing": True,
                "kwargs": {"max_turns": group.max_turns},
            }
        ],
        "environment": {"type": group.harbor_environment, "delete": True},
        "n_attempts": group.group_size,
        "n_concurrent_trials": group.group_size,
        "retry": {"max_retries": 0},
    }
    if group.harbor_hub:
        # Harbor Hub runs registry tasks in its own sandboxes.
        config["tasks"] = [{"name": _registry_name(group.task)}]
        del config["environment"]
    return config


async def _run_job(
    client: AsyncHarbor, session: RelaySession, group: HarborRelayGroupBuilder, n_rollouts: int
) -> list[RolloutSummary]:
    """Run ``n_rollouts`` of the group's task as one Harbor job and return their summaries."""
    config = {**_job_config(group), "n_attempts": n_rollouts, "n_concurrent_trials": n_rollouts}
    job = await client.jobs.submit(config, relay_inference=True, session_id=session.session_id)
    logger.info("Harbor job %s using relay session %s", job.job_id, session.session_id)
    try:
        while (await client.jobs.get(job.job_id)).state not in {"finished", "cancelled"}:
            # A Harbor Hub rollout takes minutes, so poll the shared API less often.
            await session.wait(5 if group.harbor_hub else 1)
    except BaseException:
        # A failure here must not replace the error or cancellation being handled.
        try:
            await client.jobs.cancel(job.job_id)
            session.discard_rollouts(await _list_rollouts(client, job.job_id))
        except Exception:
            logger.exception(
                "Failed to cancel Harbor job %s and discard its captured turns", job.job_id
            )
        raise
    return await _list_rollouts(client, job.job_id)


async def _list_rollouts(client: AsyncHarbor, job_id: UUID | str) -> list[RolloutSummary]:
    rollouts: list[RolloutSummary] = []
    token = ""
    while True:
        page = await client.rollouts.list(job_ids=[job_id], page_token=token)
        rollouts.extend(page.items)
        if not page.next_page_token:
            return rollouts
        token = page.next_page_token


if __name__ == "__main__":
    asyncio.run(train_on_dataset(chz.entrypoint(DatasetCLIConfig)))
