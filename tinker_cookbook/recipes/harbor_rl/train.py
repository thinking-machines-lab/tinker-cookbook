"""CLI entry point for Harbor RL training."""

from __future__ import annotations

import asyncio
import logging
import os
from collections import defaultdict
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

import chz
import tinker
from aiohttp import web
from typing_extensions import override

from tinker_cookbook import cli_utils, model_info
from tinker_cookbook.capture import current_scope
from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter, TokensWithLogprobs
from tinker_cookbook.recipes.harbor_rl.harbor_env import (
    HarborDataset,
    HarborDatasetBuilder,
    HarborTask,
    SandboxFactory,
)
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.rl.train import AsyncConfig, Config, main
from tinker_cookbook.rl.types import (
    RLDataset,
    RLDatasetBuilder,
    RolloutLoop,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

if TYPE_CHECKING:
    from harbor import AsyncHarbor  # pyright: ignore[reportMissingImports]
    from harbor.server.models import RolloutSummary  # pyright: ignore[reportMissingImports]

    from tinker_cookbook.capture.proxy.app import SampleResponseLike

logger = logging.getLogger(__name__)


@chz.chz
class CLIConfig:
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
    max_trajectory_tokens: int = 32 * 1024
    max_generation_tokens: int | None = None
    context_overflow_reward: float = -0.1

    # Training hyperparameters
    group_size: int = 4
    groups_per_batch: int = 8
    learning_rate: float = 1e-5
    kl_penalty_coef: float = 0.0
    num_substeps: int = 1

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
    harbor_server_url: str | None = None
    # Harbor environment type that jobs submitted to harbor_server_url run in.
    harbor_environment: str = "modal"
    # Harbor agent that runs each rollout of those jobs.
    harbor_agent: str = "pi"
    base_url: str | None = None
    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"

    # Setting this enables async training; see AsyncConfig.sampling_steps_ahead.
    sampling_steps_ahead: int | None = None
    # Deprecated; use sampling_steps_ahead.
    max_steps_off_policy: int | None = None

    max_steps: int | None = None


# With harbor_server_url, the Harbor server runs the sandboxes, the agent's tools and
# context, and the grader, so the training loop has nowhere to apply these options.
_DIRECT_MODE_OPTIONS = (
    "sandbox_timeout",
    "command_timeout",
    "grader_timeout",
    "max_trajectory_tokens",
    "max_generation_tokens",
    "context_overflow_reward",
)


def _reject_direct_mode_options(
    cli_config: CLIConfig, sandbox_factory: SandboxFactory | None
) -> None:
    defaults = CLIConfig()
    unsupported = [
        name
        for name in _DIRECT_MODE_OPTIONS
        if getattr(cli_config, name) != getattr(defaults, name)
    ]
    if sandbox_factory is not None:
        unsupported.append("sandbox_factory")
    if unsupported:
        raise ValueError(
            f"{', '.join(unsupported)} cannot be set together with harbor_server_url: the "
            "Harbor server runs the sandboxes, tools and grading. Remove these options, or "
            "unset harbor_server_url to run sandboxes from the training loop."
        )


async def cli_main(
    cli_config: CLIConfig,
    tasks: list[HarborTask],
    sandbox_factory: SandboxFactory | None = None,
) -> None:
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

    dataset_builder: RLDatasetBuilder
    if cli_config.harbor_server_url:
        _reject_direct_mode_options(cli_config, sandbox_factory)
        dataset_builder = HarborRelayDatasetBuilder(
            tasks=tasks,
            batch_size=cli_config.groups_per_batch,
            group_size=cli_config.group_size,
            model_name=cli_config.model_name,
            harbor_server_url=cli_config.harbor_server_url,
            harbor_environment=cli_config.harbor_environment,
            harbor_agent=cli_config.harbor_agent,
            renderer_name=renderer_name,
            max_turns=cli_config.max_turns,
        )
    else:
        if cli_config.harbor_environment != CLIConfig().harbor_environment:
            raise ValueError(
                "harbor_environment only applies together with harbor_server_url. Without a "
                "Harbor server, pass a sandbox_factory to cli_main() to change the sandbox "
                "backend."
            )
        if cli_config.harbor_agent != CLIConfig().harbor_agent:
            raise ValueError(
                "harbor_agent only applies together with harbor_server_url. Without a Harbor "
                "server, the training loop runs its own agent loop."
            )
        dataset_builder = HarborDatasetBuilder(
            tasks=tasks,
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

    if not cli_config.harbor_server_url:
        await main(config)
    else:
        from tinker_cookbook.capture.store import capture_to_store

        with capture_to_store(run_name, data_dir=Path(log_path) / "capture"):
            async with _relay_sessions():
                await main(config)


class RelaySession:
    """Share one policy sampler and connector across active Harbor jobs."""

    def __init__(self, policy: TinkerTokenCompleter):
        self.session_id = str(uuid4())
        self.ready = asyncio.Event()
        self.finished = asyncio.Event()
        self.jobs = 0
        self.policy = policy
        self.turns: dict[str, list[Transition]] = defaultdict(list)

    async def sample(
        self, prompt: tinker.ModelInput, num_samples: int, sampling_params: tinker.SamplingParams
    ) -> SampleResponseLike:
        rollout_id = current_scope().get("rollout_id")
        if not isinstance(rollout_id, str):
            raise ValueError("Inference request is missing its Harbor rollout ID")
        params = sampling_params.model_copy(
            update={
                "max_tokens": min(
                    sampling_params.max_tokens or self.policy.max_tokens, self.policy.max_tokens
                ),
                "temperature": self.policy.temperature,
            }
        )
        response = await self.policy.sampling_client.sample(prompt, num_samples, params)
        action = TokensWithLogprobs.from_sample_response(response)
        self.turns[rollout_id].append(Transition(prompt, action, reward=0, episode_done=False))
        # Pyright cannot match the SDK's cached tokens property to the proxy protocol.
        return cast("SampleResponseLike", response)

    def finish_rollout(self, rollout: RolloutSummary) -> tuple[Trajectory, float]:
        """Return the rollout's captured trajectory and Harbor's reward for the episode."""
        reward = (rollout.rewards or {}).get("reward")
        turns = self.turns.pop(str(rollout.id), [])
        if reward is None or not turns:
            raise ValueError(
                f"Incomplete Harbor rollout {rollout.id}: error_type={rollout.error_type}, "
                f"reward_present={reward is not None}, captured_turns={len(turns)}"
            )
        turns[-1].episode_done = True
        logger.info("Harbor rollout %s: reward=%s, samples=%d", rollout.id, reward, len(turns))
        return Trajectory(turns, final_ob=tinker.ModelInput.empty()), float(reward)

    def discard_rollouts(self, rollouts: Iterable[RolloutSummary]) -> None:
        """Drop the captured turns of rollouts that will not be trained on."""
        for rollout in rollouts:
            self.turns.pop(str(rollout.id), None)


@dataclass
class RelaySessions:
    connectors: asyncio.TaskGroup
    active: dict[tuple[tinker.SamplingClient, int, float], RelaySession] = field(
        default_factory=dict
    )


_relays = ContextVar[RelaySessions]("harbor_relay_sessions")


@asynccontextmanager
async def _relay_sessions() -> AsyncIterator[None]:
    async with asyncio.TaskGroup() as connectors:
        token = _relays.set(RelaySessions(connectors))
        try:
            yield
        finally:
            _relays.reset(token)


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

    @asynccontextmanager
    async def _session(self, policy: TinkerTokenCompleter) -> AsyncIterator[RelaySession]:
        # The training loop wraps the same sampling client in a new completer for each group.
        key = (policy.sampling_client, policy.max_tokens, policy.temperature)
        relays = _relays.get()
        session = relays.active.get(key)
        if session is None:
            session = relays.active[key] = RelaySession(policy)
            relays.connectors.create_task(_serve_session(session, self))
        session.jobs += 1
        try:
            await session.ready.wait()
            yield session
        finally:
            session.jobs -= 1
            if session.jobs == 0:
                del relays.active[key]
                session.finished.set()

    @override
    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        from harbor import AsyncHarbor  # pyright: ignore[reportMissingImports]

        async with (
            self._session(cast(TinkerTokenCompleter, policy)) as session,
            AsyncHarbor(base_url=self.harbor_server_url) as client,
        ):
            summaries = await _run_job(client, session, self)
            try:
                rollouts = [session.finish_rollout(summary) for summary in summaries]
            finally:
                # The session outlives this group, so an incomplete rollout must not
                # leave the rest of the group's turns behind.
                session.discard_rollouts(summaries)
            if len(rollouts) != self.group_size:
                raise ValueError(
                    f"Incomplete Harbor rollout group: expected {self.group_size} rollouts, "
                    f"received {len(rollouts)}"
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
    """Build an RL dataset whose rollout groups run as Harbor server jobs."""

    tasks: list[HarborTask]
    batch_size: int
    group_size: int
    model_name: str
    harbor_server_url: str
    harbor_environment: str = "modal"
    harbor_agent: str = "pi"
    renderer_name: str | None = None
    max_turns: int = 10

    def _make_group_builders(self, group_size: int) -> list[HarborRelayGroupBuilder]:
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
            )
            for task in self.tasks
        ]

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        return (
            HarborDataset(self._make_group_builders(self.group_size), self.batch_size),
            HarborDataset(self._make_group_builders(group_size=1), self.batch_size),
        )


async def _serve_session(session: RelaySession, group: HarborRelayGroupBuilder) -> None:
    from harbor.constants import HARBOR_API_VERSION  # pyright: ignore[reportMissingImports]

    from tinker_cookbook.capture.proxy.app import ProxyDeps, make_app
    from tinker_cookbook.recipes.harbor_rl.connector import Connector

    renderer = get_renderer(
        group.renderer_name or model_info.get_recommended_renderer_name(group.model_name),
        get_tokenizer(group.model_name),
        model_name=group.model_name,
    )
    app = make_app(ProxyDeps(renderer, session, group.model_name))
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]
        connector = Connector(
            group.harbor_server_url,
            f"http://127.0.0.1:{port}",
            session_id=session.session_id,
            api_key=os.getenv("HARBOR_API_KEY"),
            # The version AsyncHarbor sends; a Harbor server rejects any other.
            api_version=HARBOR_API_VERSION,
        )
        async with asyncio.TaskGroup() as tg:
            connection = tg.create_task(connector.run())
            try:
                await asyncio.wait_for(connector.ready.wait(), 30)
                session.ready.set()
                await session.finished.wait()
            finally:
                connection.cancel()
    finally:
        await runner.cleanup()


async def _run_job(
    client: AsyncHarbor, session: RelaySession, group: HarborRelayGroupBuilder
) -> list[RolloutSummary]:
    """Run one Harbor job to a terminal state and return its rollout summaries."""
    job = await client.jobs.submit(
        {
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
        },
        relay_inference=True,
        session_id=session.session_id,
    )
    logger.info("Harbor job %s using relay session %s", job.job_id, session.session_id)
    try:
        while (await client.jobs.get(job.job_id)).state not in {"finished", "cancelled"}:
            await asyncio.sleep(1)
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
