import asyncio
import logging
import numbers
from collections import Counter
from concurrent.futures import Executor
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import tinker

from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
from tinker_cookbook.rl.rollout_runner import run_rollout
from tinker_cookbook.rl.rollout_settings import with_rollout_settings
from tinker_cookbook.rl.rollout_strategy import FailFast, RolloutStrategy
from tinker_cookbook.rl.types import (
    Env,
    EnvGroupBuilder,
    Metrics,
    RolloutLoop,
    StopReason,
    Trajectory,
    TrajectoryGroup,
)
from tinker_cookbook.utils import logtree, trace
from tinker_cookbook.utils.deprecation import warn_deprecated
from tinker_cookbook.utils.misc_utils import all_same

logger = logging.getLogger(__name__)


@dataclass
class RolloutErrorCounter:
    """Accumulates rollout error counts from :class:`TrajectoryGroup` results.

    Lives in the main event loop only — never crosses thread/process boundaries.
    Error information reaches the counter via :attr:`TrajectoryGroup.rollout_errors`,
    which is embedded in the return value (pickleable, safe for any executor).
    """

    _counts: Counter[str] = field(default_factory=Counter)
    _groups_skipped: int = 0

    def ingest(self, result: TrajectoryGroup | None) -> None:
        """Absorb error info from a single rollout result.

        If ``result`` is ``None`` (indicating the group was skipped entirely),
        the skipped-group counter is incremented.  Otherwise, each error
        recorded in ``result.rollout_errors`` is added to the cumulative
        error-type counts.

        Args:
            result (TrajectoryGroup | None): A completed trajectory group, or
                ``None`` if the group was skipped (e.g. all trajectories failed
                or rewards were constant).

        Example::

            counter = RolloutErrorCounter()
            result = await do_group_rollout(builder, policy)
            counter.ingest(result)
        """
        if result is None:
            self._groups_skipped += 1
            return
        for err in result.rollout_errors:
            self._counts[err.error_type] += 1

    def get_metrics(self, prefix: str = "rollout_errors") -> dict[str, float]:
        """Return cumulative error metrics as a flat dictionary.

        Counters are monotonically increasing across calls.  The returned
        dictionary is suitable for passing directly to ``ml_log.log_metrics``.

        Args:
            prefix (str): Key prefix for all emitted metric names.  Defaults to
                ``"rollout_errors"``.

        Returns:
            dict[str, float]: Mapping of ``"{prefix}/{error_type}"`` to counts,
                plus ``"{prefix}/total"`` and ``"{prefix}/groups_skipped"``
                summary keys.  Empty dict if no errors have been recorded.

        Example::

            counter = RolloutErrorCounter()
            counter.ingest(result)
            ml_log.log_metrics(counter.get_metrics(), step=step)
        """
        out: dict[str, float] = {}
        if self._counts or self._groups_skipped > 0:
            for k, v in self._counts.items():
                out[f"{prefix}/{k}"] = float(v)
            out[f"{prefix}/total"] = float(sum(self._counts.values()))
            out[f"{prefix}/groups_skipped"] = float(self._groups_skipped)
        return out


def _log_transition_logs(logs: dict[str, Any]) -> None:
    """Render transition logs in a readable structure without truncating table cells."""
    if not logs:
        return
    with logtree.scope_header("Diagnostics"):
        for key, value in logs.items():
            text = str(value)
            if "\n" in text or len(text) > 120:
                logtree.details(text, summary=key, pre=True)
            else:
                logtree.log_text(f"{key}: {text}")


def _log_transition_metrics(metrics: dict[str, Any] | None) -> None:
    """Render transition metrics in a compact, always-visible table."""
    if not metrics:
        return
    formatted_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, numbers.Real):
            formatted_metrics[key] = f"{float(value):.3f}"
        else:
            formatted_metrics[key] = str(value)
    with logtree.scope_header("Step Metrics"):
        logtree.table_from_dict(
            formatted_metrics,
            caption="Metrics emitted by env.step",
        )


def _log_single_trajectory_details(traj: Trajectory, final_reward: float) -> None:
    with logtree.scope_header("Episode Details"):
        for turn_idx, transition in enumerate(traj.transitions, start=1):
            with logtree.scope_header(f"Turn {turn_idx}"):
                logtree.table_from_dict(
                    {
                        "ob_len": transition.ob.length,
                        "ac_len": len(transition.ac.tokens),
                        "step_reward": f"{transition.reward:.3f}",
                    },
                    caption="Step stats",
                )
                _log_transition_metrics(transition.metrics)
                _log_transition_logs(transition.logs)

        logtree.table_from_dict(
            {
                "num_turns": len(traj.transitions),
                "final_ob_len": traj.final_ob.length,
                "sum_step_rewards": f"{sum(t.reward for t in traj.transitions):.3f}",
                "final_group_reward": f"{final_reward:.3f}",
                "total_return": f"{sum(t.reward for t in traj.transitions) + final_reward:.3f}",
            },
            caption="Episode totals",
        )


async def do_single_rollout(policy: TokenCompleter, env: Env) -> Trajectory:
    """Run a single rollout (one complete episode) in the given environment.

    Repeatedly queries the policy for actions and steps the environment until
    the episode terminates.  Env logging (if any) goes into whatever logtree
    scope the caller has set up.

    This is a thin wrapper over the single rollout-loop implementation,
    :func:`~tinker_cookbook.rl.rollout_runner.run_rollout`, called with no
    limits and no hooks (the unconfigured loop).  Use
    ``run_rollout`` directly to configure per-rollout budgets, timeouts, or
    hooks.

    Args:
        policy (TokenCompleter): The token-level policy used to generate
            actions (token sequences) from observations.
        env (Env): A single-use environment instance.  Must not be reused
            after this call returns.

    Returns:
        Trajectory: The complete sequence of transitions plus the final
            observation after the episode ends.  If the environment reports
            :class:`~tinker_cookbook.rl.types.InitialObservationOverflow`
            (initial prompt already over budget), the trajectory contains a
            single synthetic transition with empty observation/action and
            ``stop_reason="max_tokens"``, and no sampling call is made.

    Example::

        env = my_env_builder.build_one()
        policy = TinkerTokenCompleter(sampling_client, max_tokens=1024)
        trajectory = await do_single_rollout(policy, env)
    """
    return await run_rollout(policy, env)


def _should_skip_group_grading(
    termination: TerminationRewardPolicy | None, trajectories: list[Trajectory]
) -> bool:
    """Whether ``compute_group_rewards`` can be skipped entirely for this group.

    The per-trajectory triple condition for skip-grading is: the trajectory
    stopped with ``rollout_timeout``, AND ``zero_reward_on_limit`` is set, AND
    ``rollout_timeout`` is in ``limit_stop_reasons`` (so the graded reward
    would be clamped to at most 0.0 anyway).  ``compute_group_rewards`` is
    group-simultaneous — it grades all trajectories in one call — so the call
    is skipped only when *every* trajectory in the group satisfies the triple
    condition; if any member needs real grading, the full group is passed
    through unchanged (pairwise/group graders keep seeing the whole group)
    and the timed-out members' rewards are handled by the zero clamp instead.
    """
    return (
        termination is not None
        and termination.skip_grading_on_timeout
        and termination.zero_reward_on_limit
        and StopReason.ROLLOUT_TIMEOUT in termination.limit_stop_reasons
        and len(trajectories) > 0
        and all(traj.stop_reason == StopReason.ROLLOUT_TIMEOUT for traj in trajectories)
    )


def _apply_zero_reward_on_limit(
    termination: TerminationRewardPolicy,
    trajectories: list[Trajectory],
    rewards_G: list[float],
    metrics_G: list[Metrics],
) -> None:
    """Clamp limit-stopped trajectories' total rewards to ``min(reward, 0.0)``.

    Grade-then-clamp: called *after* ``compute_group_rewards``, keyed off
    ``Trajectory.stop_reason``.  The total reward of a trajectory is the sum
    of its per-step rewards plus the group-level reward, so the clamp is
    implemented by lowering the group-level reward until the total is 0.0
    (negative totals pass through unchanged).  Mutates ``rewards_G`` /
    ``metrics_G`` in place; clamped members are marked with
    ``metrics["zero_reward_on_limit"] = 1.0``.
    """
    if not termination.zero_reward_on_limit:
        return
    for i, traj in enumerate(trajectories):
        if traj.stop_reason is None or traj.stop_reason not in termination.limit_stop_reasons:
            continue
        step_sum = sum(transition.reward for transition in traj.transitions)
        if step_sum + rewards_G[i] > 0.0:
            # Setting the group-level reward to -step_sum makes the total
            # exactly 0.0 (avoids floating-point residue from subtraction).
            rewards_G[i] = -step_sum
            metrics_G[i] = {**metrics_G[i], "zero_reward_on_limit": 1.0}


async def _run_env_group_rollout(
    env_group_builder: EnvGroupBuilder, policy: TokenCompleter
) -> TrajectoryGroup:
    """Collect and grade one group using the builder's own rollout settings.

    Executes rollouts with ``env_group_builder.rollout_strategy()``
    (:class:`FailFast` when that is ``None``), calls ``compute_group_rewards``,
    and applies ``env_group_builder.termination_policy()``: the group grading
    call is bounded by ``grader_timeout_seconds``, skipped entirely when every
    trajectory satisfies the skip-grading-on-timeout triple condition, and
    limit-stopped trajectories are clamped to ``min(reward, 0.0)`` afterwards
    (grade-then-clamp).
    """
    strategy = env_group_builder.rollout_strategy()
    if strategy is None:
        strategy = FailFast()
    termination = env_group_builder.termination_policy()

    result = await strategy.execute(env_group_builder, policy)

    if _should_skip_group_grading(termination, result.trajectories):
        # Every trajectory timed out and would be clamped to <= 0.0
        # anyway: skip the (possibly expensive) grading call and use 0.0.
        rewards_and_metrics_G = [(0.0, {}) for _ in result.trajectories]
    else:
        async with trace.scope_span("compute_group_rewards"):
            grader_timeout = termination.grader_timeout_seconds if termination is not None else None
            async with asyncio.timeout(grader_timeout):
                rewards_and_metrics_G = await env_group_builder.compute_group_rewards(
                    result.trajectories, result.envs
                )
    rewards_zip_G, metrics_zip_G = zip(*rewards_and_metrics_G, strict=True)
    rewards_G: list[float] = list(rewards_zip_G)
    metrics_G: list[Metrics] = list(metrics_zip_G)

    if termination is not None:
        _apply_zero_reward_on_limit(termination, result.trajectories, rewards_G, metrics_G)

    return TrajectoryGroup(
        result.trajectories,
        rewards_G,
        metrics_G,
        rollout_errors=result.errors,
        num_missing_trajectories=result.num_missing_trajectories,
    )


# TODO(remove in 0.9.0): drop these two helpers together with the ``strategy``
# and ``termination`` parameters of do_group_rollout,
# do_group_rollout_and_filter_constant_reward, and RLTestSetEvaluator.
def _apply_deprecated_rollout_overrides(
    rollout_loop: RolloutLoop,
    strategy: RolloutStrategy | None,
    termination: TerminationRewardPolicy | None,
) -> EnvGroupBuilder:
    """Apply the deprecated per-call overrides to an :class:`EnvGroupBuilder`.

    The overrides only mean something for an :class:`EnvGroupBuilder`.  Any
    other :class:`RolloutLoop` owns its retries and grading, so passing them
    with one raises ``TypeError``.
    """
    if not isinstance(rollout_loop, EnvGroupBuilder):
        raise TypeError(
            f"strategy / termination apply only to an EnvGroupBuilder, but got "
            f"{type(rollout_loop).__name__}, which runs its own rollouts."
        )
    return with_rollout_settings(rollout_loop, strategy=strategy, termination=termination)


def _wrap_deprecated_rollout_overrides(
    caller: str,
    rollout_loop: RolloutLoop,
    strategy: RolloutStrategy | None,
    termination: TerminationRewardPolicy | None,
) -> EnvGroupBuilder:
    """Warn about the deprecated per-call overrides and apply them."""
    warn_deprecated(
        f"{caller}(strategy=..., termination=...)",
        removal_version="0.9.0",
        message="Configure rollout_strategy() / termination_policy() on your EnvGroupBuilder instead.",
        stacklevel=3,
    )
    return _apply_deprecated_rollout_overrides(rollout_loop, strategy, termination)


@logtree.scope_header_decorator("Group Rollout")
async def do_group_rollout(
    rollout_loop: RolloutLoop,
    policy: TokenCompleter,
    strategy: RolloutStrategy | None = None,
    termination: TerminationRewardPolicy | None = None,
) -> TrajectoryGroup:
    """Run one rollout loop, log its trajectories, and clean it up.

    Calls ``rollout_loop.run(policy)``, checks that the returned group's lists
    line up, and logs per-trajectory details via logtree.  ``cleanup()`` is
    guaranteed, and shielded from cancellation, even if an error occurs.

    For an :class:`EnvGroupBuilder`, ``run()`` creates the environments,
    executes rollouts using the builder's ``rollout_strategy()``, and computes
    group-level rewards under its ``termination_policy()``.

    Args:
        rollout_loop (RolloutLoop): What runs this rollout group, typically an
            :class:`EnvGroupBuilder`.
        policy (TokenCompleter): The token-level policy used to generate
            actions during each rollout.
        strategy (RolloutStrategy | None): Deprecated; will be removed in
            0.9.0.  Overrides an :class:`EnvGroupBuilder`'s
            ``rollout_strategy()``.  Return the strategy from
            ``rollout_strategy()`` instead, or attach it with
            :func:`~tinker_cookbook.rl.rollout_settings.with_rollout_settings`.
        termination (TerminationRewardPolicy | None): Deprecated; will be
            removed in 0.9.0.  Overrides an :class:`EnvGroupBuilder`'s
            ``termination_policy()``.  Return the policy from
            ``termination_policy()`` instead, or attach it with
            :func:`~tinker_cookbook.rl.rollout_settings.with_rollout_settings`.

    Returns:
        TrajectoryGroup: The collected trajectories, per-trajectory rewards,
            per-trajectory metrics, and any rollout errors.

    Raises:
        AllTrajectoriesFailedError: If an :class:`EnvGroupBuilder`'s strategy
            exhausts all retries without producing any successful
            trajectories (propagated from the strategy).
        TimeoutError: If an :class:`EnvGroupBuilder`'s termination policy sets
            ``grader_timeout_seconds`` and ``compute_group_rewards`` exceeds it
            (a group-level error).
        ValueError: If the returned group's ``trajectories_G``,
            ``final_rewards_G``, and ``metrics_G`` differ in length, or its
            ``num_missing_trajectories`` is not a nonnegative integer.
        TypeError: If the deprecated ``strategy`` or ``termination`` is passed
            with a ``rollout_loop`` that is not an :class:`EnvGroupBuilder`.

    Example::

        group = await do_group_rollout(rollout_loop, policy)
        rewards = group.get_total_rewards()
    """
    if strategy is not None or termination is not None:
        rollout_loop = _wrap_deprecated_rollout_overrides(
            "do_group_rollout", rollout_loop, strategy, termination
        )
    try:
        group = await rollout_loop.run(policy)
        if not (len(group.trajectories_G) == len(group.final_rewards_G) == len(group.metrics_G)):
            raise ValueError(
                "TrajectoryGroup field lengths must match: "
                f"trajectories_G={len(group.trajectories_G)}, "
                f"final_rewards_G={len(group.final_rewards_G)}, "
                f"metrics_G={len(group.metrics_G)}"
            )

        missing = group.num_missing_trajectories
        if isinstance(missing, bool) or not isinstance(missing, int) or missing < 0:
            raise ValueError("num_missing_trajectories must be a nonnegative integer")

        with logtree.scope_header("Trajectory Details"):
            for traj_idx, (traj, final_reward) in enumerate(
                zip(group.trajectories_G, group.final_rewards_G, strict=True)
            ):
                with logtree.scope_header(f"Trajectory {traj_idx} Episode"):
                    _log_single_trajectory_details(traj, final_reward)

        return group
    finally:
        # cleanup() is not wrapped in try/except; implementations must handle failures
        # internally and not raise, or exceptions here will mask rollout errors.
        # It is shielded so that cancelling the rollout (e.g. when async training ends),
        # even more than once, still lets it finish releasing resources such as
        # sandboxes; the cancellation is re-raised once cleanup is done.
        cleanup_task = asyncio.ensure_future(rollout_loop.cleanup())
        cancelled = False
        while not cleanup_task.done():
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError
        cleanup_task.result()


# ---------------------------------------------------------------------------
# Rollout executor — allows offloading group rollouts to processes/Ray/etc.
# ---------------------------------------------------------------------------

_rollout_executor: ContextVar[Executor | None] = ContextVar("rollout_executor", default=None)


def set_rollout_executor(executor: Executor | None) -> None:
    """Set the executor used for group rollouts.

    When set, ``do_group_rollout_and_filter_constant_reward`` dispatches each
    rollout via ``loop.run_in_executor(executor, ...)`` instead of running it
    as an asyncio coroutine in the current process.

    Pass any ``concurrent.futures.Executor`` -- ``ProcessPoolExecutor`` works
    out of the box, or wrap Ray / custom cluster dispatchers as ``Executor``.
    ``ProcessPoolExecutor`` must use the ``"spawn"`` (or ``"forkserver"``)
    start method: the Tinker client's background event-loop thread does not
    survive ``fork()``, so fork-started workers hang silently. The default
    start method on Linux is ``fork``, so pass ``mp_context`` explicitly.

    Pass ``None`` to revert to the default in-process async behavior.

    Args:
        executor (Executor | None): The executor to use for dispatching
            rollout tasks, or ``None`` to run rollouts in-process.

    Raises:
        ValueError: If ``executor`` is a ``ProcessPoolExecutor`` using the
            ``fork`` start method.

    Example::

        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        set_rollout_executor(
            ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"))
        )
        # ... run training ...
        set_rollout_executor(None)  # revert to in-process
    """
    _check_executor_start_method(executor)
    _rollout_executor.set(executor)


def _check_executor_start_method(executor: Executor | None) -> None:
    """Reject process pools whose workers are created via ``fork``.

    The Tinker client runs a background event-loop thread that does not
    survive ``fork()``; workers in a fork-started pool deadlock silently
    when they touch the client. Fail fast at registration time instead.
    """
    mp_context = getattr(executor, "_mp_context", None)
    get_start_method = getattr(mp_context, "get_start_method", None)
    if get_start_method is not None and get_start_method() == "fork":
        raise ValueError(
            "This ProcessPoolExecutor uses the 'fork' start method (the default on "
            "Linux). Worker processes created via fork() hang when using the Tinker "
            "client, because its background threads do not survive fork(). Create "
            "the pool with ProcessPoolExecutor(..., "
            'mp_context=multiprocessing.get_context("spawn")) '
            "(or 'forkserver') instead."
        )


def get_rollout_executor() -> Executor | None:
    """Get the current rollout executor.

    Returns:
        Executor | None: The active executor, or ``None`` if rollouts run
            as in-process async coroutines (the default).
    """
    return _rollout_executor.get()


@dataclass(frozen=True)
class _RolloutTask:
    """Pickleable bundle of inputs for cross-process rollout dispatch."""

    sampling_client: tinker.SamplingClient
    rollout_loop: RolloutLoop
    max_tokens: int
    temperature: float
    remove_constant_reward_groups: bool
    enable_logging: bool
    catch_group_errors: bool = False


def _run_rollout_sync(task: _RolloutTask) -> TrajectoryGroup | None:
    """Entry point for executor workers. Runs the async rollout in a fresh event loop.

    Called by ``loop.run_in_executor()`` — must be a module-level sync function
    so it can be pickled for ``ProcessPoolExecutor``.
    """
    return asyncio.run(
        _do_group_rollout_and_filter_constant_reward_impl(
            task.sampling_client,
            task.rollout_loop,
            task.max_tokens,
            task.temperature,
            task.remove_constant_reward_groups,
            task.enable_logging,
            task.catch_group_errors,
        )
    )


@trace.scope
async def do_group_rollout_and_filter_constant_reward(
    sampling_client: tinker.SamplingClient,
    rollout_loop: RolloutLoop,
    max_tokens: int,
    temperature: float,
    do_remove_constant_reward_groups: bool,
    enable_logging: bool = True,
    strategy: RolloutStrategy | None = None,
    termination: TerminationRewardPolicy | None = None,
    *,
    catch_group_errors: bool = False,
) -> TrajectoryGroup | None:
    """Run a group rollout, optionally dispatching to an external executor.

    When a rollout executor is set (via :func:`set_rollout_executor`), inputs
    are bundled into a pickleable ``_RolloutTask`` and dispatched via
    ``loop.run_in_executor()``.  Otherwise, runs as an asyncio coroutine
    in the current process (zero overhead).

    Groups where all trajectories receive the same reward are optionally
    filtered out (returned as ``None``), since they provide no gradient
    signal for advantage-based RL algorithms.

    Args:
        sampling_client (tinker.SamplingClient): Tinker sampling client used
            to construct the token-level policy.
        rollout_loop (RolloutLoop): What runs this rollout group, typically
            an :class:`EnvGroupBuilder`.
        max_tokens (int): Maximum number of tokens the policy may generate
            per action.
        temperature (float): Sampling temperature for the policy.
        do_remove_constant_reward_groups (bool): If ``True``, return ``None``
            when all trajectories in the group receive identical total rewards.
        enable_logging (bool): Whether to enable logtree logging for this
            rollout.  Defaults to ``True``.
        strategy (RolloutStrategy | None): Deprecated; will be removed in
            0.9.0 (see :func:`do_group_rollout`).  When passed, it also turns
            on ``catch_group_errors`` if the strategy has
            ``catches_group_errors``.
        termination (TerminationRewardPolicy | None): Deprecated; will be
            removed in 0.9.0 (see :func:`do_group_rollout`).
        catch_group_errors (bool): If ``True``, an exception raised by
            ``rollout_loop.run()`` (for an :class:`EnvGroupBuilder`:
            ``make_envs``, ``compute_group_rewards``, a rollout error the
            strategy does not absorb) is logged and the group is skipped
            (returns ``None``).  If ``False`` (default), it propagates.  A
            group whose strategy ran out of retries
            (:class:`~tinker_cookbook.exceptions.AllTrajectoriesFailedError`)
            is skipped either way.

    Returns:
        TrajectoryGroup | None: The completed trajectory group, or ``None``
            if the group was skipped due to constant rewards or a caught
            rollout error.

    Example::

        result = await do_group_rollout_and_filter_constant_reward(
            sampling_client=sampler,
            rollout_loop=builder,
            max_tokens=1024,
            temperature=0.7,
            do_remove_constant_reward_groups=True,
        )
        if result is not None:
            rewards = result.get_total_rewards()
    """
    if strategy is not None or termination is not None:
        rollout_loop = _wrap_deprecated_rollout_overrides(
            "do_group_rollout_and_filter_constant_reward", rollout_loop, strategy, termination
        )
        if strategy is not None and strategy.catches_group_errors:
            catch_group_errors = True

    executor = get_rollout_executor()
    if executor is not None:
        task = _RolloutTask(
            sampling_client=sampling_client,
            rollout_loop=rollout_loop,
            max_tokens=max_tokens,
            temperature=temperature,
            remove_constant_reward_groups=do_remove_constant_reward_groups,
            enable_logging=enable_logging,
            catch_group_errors=catch_group_errors,
        )
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(executor, _run_rollout_sync, task)

    return await _do_group_rollout_and_filter_constant_reward_impl(
        sampling_client,
        rollout_loop,
        max_tokens,
        temperature,
        do_remove_constant_reward_groups,
        enable_logging,
        catch_group_errors,
    )


async def _do_group_rollout_and_filter_constant_reward_impl(
    sampling_client: tinker.SamplingClient,
    rollout_loop: RolloutLoop,
    max_tokens: int,
    temperature: float,
    do_remove_constant_reward_groups: bool,
    enable_logging: bool = True,
    catch_group_errors: bool = False,
) -> TrajectoryGroup | None:
    policy = TinkerTokenCompleter(sampling_client, max_tokens=max_tokens, temperature=temperature)

    try:
        with logtree.optional_enable_logging(enable_logging):
            trajectory_group = await do_group_rollout(rollout_loop, policy)
    except AllTrajectoriesFailedError as e:
        # All retries exhausted — already logged per-trajectory inside the strategy
        logger.warning(str(e))
        return None
    except Exception as e:
        if not catch_group_errors:
            raise
        logger.warning(f"Rollout error ({type(e).__name__}), skipping group: {e}")
        return None

    # Remove if all trajectories have the same reward
    if do_remove_constant_reward_groups and all_same(trajectory_group.get_total_rewards()):
        return None
    return trajectory_group
