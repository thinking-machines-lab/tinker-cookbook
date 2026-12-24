"""Basic interfaces and types for reinforcement learning.

This module defines the core abstractions for RL training in Tinker:

- **RolloutLoop**: turns the model being trained into one group of graded
  trajectories.  **Env** and **EnvGroupBuilder** are the environment protocol
  that most users implement; an :class:`EnvGroupBuilder` is a
  :class:`RolloutLoop` that steps Python environments.
- **Trajectory**, **Transition**, **TrajectoryGroup**: data containers that flow
  through the rollout and training pipeline.
- **RLDataset** and **RLDatasetBuilder**: dataset interfaces consumed by training
  loops.

Type aliases
------------
- ``Action`` – ``list[int]`` of token IDs produced by the agent.
- ``Observation`` – ``tinker.ModelInput`` fed to the model.
- ``Logprobs`` – ``list[float]`` of per-token log-probabilities.
- ``Metrics`` – ``dict[str, float | int]`` of numeric values aggregated in logs.
- ``Logs`` – ``dict[str, str | int | float]`` of diagnostic info for display.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, TypeAlias

import chz
import tinker
from typing_extensions import TypedDict

from tinker_cookbook.completers import StopCondition, TokenCompleter, TokensWithLogprobs
from tinker_cookbook.utils.misc_utils import safezip

if TYPE_CHECKING:
    from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
    from tinker_cookbook.rl.rollout_strategy import RolloutStrategy

Action: TypeAlias = list[int]
Observation: TypeAlias = tinker.ModelInput
Logprobs: TypeAlias = list[float]
Metrics: TypeAlias = dict[str, float | int]
Logs: TypeAlias = dict[str, str | int | float]


class StopReason(StrEnum):
    """Why a trajectory ended.

    Environments that know why an episode terminated record the reason as a
    one-hot metric ``metrics["stop/<reason>"] = 1.0`` on the final transition
    (alongside any pre-existing metric keys), and the rollout loop mirrors it
    onto :attr:`Trajectory.stop_reason`.

    Not every value is produced by every environment; some values are
    reserved for rollout features that report them (e.g. sampled-token
    budgets, tool-call caps, and rollout timeouts).
    """

    COMPLETED = "completed"
    """The agent finished on its own (e.g. responded without tool calls)."""
    TOOL_STOPPED = "tool_stopped"
    """A tool signalled that the episode should stop."""
    MAX_TURNS = "max_turns"
    """The turn cap was reached."""
    MAX_TOKENS = "max_tokens"
    """The token budget was exhausted: mid-turn (sampler ``stop_reason='length'``),
    between turns (``max_trajectory_tokens`` remainder too small), or by an
    oversized initial prompt."""
    MAX_SAMPLED_TOKENS = "max_sampled_tokens"
    """The cumulative sampled-token (action-only) budget was exhausted."""
    MAX_TOOL_CALLS = "max_tool_calls"
    """The trajectory-level tool-call budget was exhausted."""
    CONTEXT_OVERFLOW = "context_overflow"
    """The rendered conversation exceeded the trajectory token budget."""
    PARSE_ERROR = "parse_error"
    """The model output (or its tool calls) failed to parse."""
    ROLLOUT_TIMEOUT = "rollout_timeout"
    """The rollout exceeded its wall-clock time budget."""


STOP_METRIC_PREFIX = "stop/"
"""Metric-key prefix for one-hot stop-reason metrics (``stop/<reason>``)."""

PARSE_ERROR_MASKED_METRIC_KEY = "parse_error_masked"
"""One-hot metric marking a transition as a masked parse-error turn.

Set by environments when a :class:`~tinker_cookbook.rl.rollout_limits.ParseErrorPolicy`
with ``mask_error_turns=True`` is active.  ``trajectory_to_data`` zeroes the
action-token loss mask and advantages for transitions carrying this metric,
so the malformed sample is excluded from training while the rest of the
trajectory trains normally."""


@dataclass(frozen=True)
class InitialObservationOverflow:
    """Sentinel returned by :meth:`Env.initial_observation` instead of an
    ``(observation, stop_condition)`` pair when the initial prompt already
    exceeds the environment's token budget.

    The rollout loop (``do_single_rollout``) converts this into an immediate
    graceful stop: a trajectory with a single synthetic transition (empty
    observation, empty action, ``episode_done=True``) carrying ``reward``,
    ``metrics``, and ``logs``, with ``Trajectory.stop_reason`` mirrored from
    the ``stop/<reason>`` metric (:attr:`StopReason.MAX_TOKENS` for prompt
    overflow).  The synthetic transition contributes no training tokens
    (``trajectory_to_data`` emits no datum for it) but its reward counts
    toward the trajectory's total, so group reward centering sees the
    overflowed member.

    Returning this sentinel (rather than raising) keeps one oversized prompt
    from failing the whole group under the ``FailFast`` rollout strategy.

    Attributes:
        reward (float): Reward assigned to the synthetic final transition
            (e.g. the environment's flat ``context_overflow_reward``).
        metrics (Metrics): Metrics for the synthetic transition; should
            include a one-hot ``stop/<reason>`` key so the stop reason is
            mirrored onto the trajectory.
        logs (Logs): Diagnostic info (e.g. the overflow description).
    """

    reward: float
    metrics: Metrics = field(default_factory=dict)
    logs: Logs = field(default_factory=dict)


@dataclass
class StepResult:
    """Result returned by :meth:`Env.step`.

    Attributes:
        reward (float): Immediate reward for this step.
        episode_done (bool): Whether the episode has ended.
        next_observation (Observation): Observation for the next step
            (or final observation if ``episode_done`` is True).
        next_stop_condition (StopCondition): Stop condition for the next
            generation.
        metrics (Metrics): Numeric values aggregated and reported in training
            logs (e.g., timing, counts).
        logs (Logs): Diagnostic info for display/debugging tools (not
            aggregated like metrics).
    """

    reward: float
    """Immediate reward for this step."""
    episode_done: bool
    """Whether the episode has ended."""
    next_observation: Observation
    """Observation for the next step (or final observation if episode_done)."""
    next_stop_condition: StopCondition
    """Stop condition for the next generation."""
    metrics: Metrics = field(default_factory=dict)
    """Numeric values aggregated and reported in training logs (e.g., timing, counts)."""
    logs: Logs = field(default_factory=dict)
    """Diagnostic info for display/debugging tools (not aggregated like metrics)."""


@dataclass
class Transition:
    """A single (observation, action, reward) tuple from a trajectory.

    Attributes:
        ob (Observation): Observation the agent saw before taking the action.
        ac (TokensWithLogprobs): Action taken (tokens and their
            log-probabilities).
        reward (float): Immediate reward received after taking the action.
        episode_done (bool): Whether this transition ended the episode.
        metrics (Metrics): Numeric values aggregated and reported in training
            logs.
        logs (Logs): Diagnostic info for display/debugging tools (not
            aggregated like metrics).
    """

    ob: Observation
    """Observation the agent saw before taking the action."""
    ac: TokensWithLogprobs
    """Action taken (tokens and their log-probabilities)."""
    reward: float
    """Immediate reward received after taking the action."""
    episode_done: bool
    """Whether this transition ended the episode."""
    metrics: Metrics = field(default_factory=dict)
    """Numeric values aggregated and reported in training logs."""
    logs: Logs = field(default_factory=dict)
    """Diagnostic info for display/debugging tools (not aggregated like metrics)."""


class ActionExtra(TypedDict, total=False):
    """Extra metadata passed alongside an action to :meth:`Env.step`.

    All fields are optional so that callers and env implementations can
    ignore keys they don't care about.  Values must be picklable (the
    rollout executor may serialise them across process boundaries).
    """

    stop_reason: tinker.StopReason
    """Why sampling stopped — ``"stop"`` (hit a stop sequence) or ``"length"``
    (hit *max_tokens* without a stop sequence)."""


class Env(ABC):
    """Stateful environment that a single agent interacts with.

    Each ``Env`` instance is **single-use**: create it, run one episode, then
    discard it. Environments are created by :meth:`EnvGroupBuilder.make_envs`.

    Implementors must override :meth:`initial_observation` and :meth:`step`.

    Example::

        class MyEnv(Env):
            def __init__(self, question: str, answer: str, renderer):
                self.question = question
                self.answer = answer
                self.renderer = renderer

            async def initial_observation(self):
                messages = [{"role": "user", "content": self.question}]
                model_input, _ = self.renderer.build_generation_prompt(messages)
                return model_input, self.renderer.get_stop_sequences()

            async def step(self, action, *, extra=None):
                response = self.renderer.tokenizer.decode(action)
                reward = 1.0 if self.answer in response else 0.0
                return StepResult(
                    reward=reward,
                    episode_done=True,
                    next_observation=tinker.ModelInput.from_ints([]),
                    next_stop_condition=[],
                )
    """

    @abstractmethod
    async def initial_observation(
        self,
    ) -> tuple[Observation, StopCondition] | InitialObservationOverflow:
        """Return the starting observation and stop condition for this episode.

        Returns:
            tuple[Observation, StopCondition] | InitialObservationOverflow:
                The initial observation (model input) and the stop condition
                for the first generation step.  Environments that enforce a
                token budget may instead return
                :class:`InitialObservationOverflow` when the initial prompt
                already exceeds it, which ends the rollout immediately and
                gracefully (no sampling call is made).
        """
        pass

    @abstractmethod
    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        """Advance the environment by one step given the agent's action.

        Args:
            action (Action): Token IDs produced by the agent.
            extra (ActionExtra | None): Optional metadata about the action,
                such as the stop reason.

        Returns:
            StepResult: The reward, next observation, and whether the episode
                is done.
        """
        pass


@dataclass(frozen=True)
class Trajectory:
    """A complete episode: a sequence of transitions from one agent in one environment.

    A trajectory is produced by running an :class:`Env` to completion.  It
    contains all transitions (observation-action-reward triples) plus the
    final observation after the last action.

    Attributes:
        transitions (list[Transition]): Ordered list of transitions in the
            episode.
        final_ob (Observation): The observation returned after the last
            action (i.e., the terminal state).
        stop_reason (str | None): Why the episode ended, when known.  Usually
            a :class:`StopReason` value, mirrored from the final transition's
            ``stop/<reason>`` metric.  ``None`` when the environment did not
            report a reason.
    """

    transitions: list[Transition]
    final_ob: Observation
    stop_reason: str | None = None


@dataclass(frozen=True)
class RolloutError:
    """A captured error from a failed trajectory rollout.

    Stored on :class:`TrajectoryGroup` so error information flows through
    return values (including across process boundaries via pickle) without
    requiring shared mutable state.

    Attributes:
        error_type (str): The exception class name, e.g.
            ``'BadRequestError'``.
        error_message (str): ``str(exception)`` -- the human-readable error
            description.
    """

    error_type: str
    """The exception class name, e.g. ``'BadRequestError'``."""
    error_message: str
    """``str(exception)`` — the human-readable error description."""


class RolloutLoop(ABC):
    """Runs one group of rollouts against a policy and returns a :class:`TrajectoryGroup`.

    This is the unit of rollout work that :class:`RLDataset` hands to the training
    and evaluation loops.  There are two ways to implement it:

    - Subclass :class:`EnvGroupBuilder` when episodes are step-by-step Python
      :class:`Env` instances.  It implements :meth:`run` from ``make_envs()`` and
      ``compute_group_rewards()``.
    - Subclass :class:`RolloutLoop` directly when something else drives the whole
      multi-turn episode loop and the grading, such as a sandboxed coding agent or
      an external rollout server.

    **Picklability:** Implementations must be pickleable (via standard ``pickle``) to support
    distributed rollout execution where rollout loops are serialized and sent to remote
    workers. Avoid storing live network connections, file handles, or other unpickleable
    objects as fields. Store configuration strings (URLs, model names, task paths) and
    construct heavy clients lazily inside ``run()``.
    """

    @abstractmethod
    async def run(self, policy: TokenCompleter) -> "TrajectoryGroup":
        """Run all rollouts for this group against *policy* and return the graded group.

        Called by :func:`~tinker_cookbook.rl.rollouts.do_group_rollout`, which then
        logs the trajectories and calls :meth:`cleanup`.  The returned
        :class:`TrajectoryGroup` must have equal-length ``trajectories_G``,
        ``final_rewards_G``, and ``metrics_G`` lists.  Per-trajectory rewards may
        be placed on transition ``reward`` fields, in ``final_rewards_G``, or both
        (:meth:`TrajectoryGroup.get_total_rewards` sums them).

        The implementation owns everything about how the group is produced:
        episodes, retries, grading, and how trajectories that stopped on a limit
        are rewarded.  Failures it tolerates can be recorded on
        ``TrajectoryGroup.rollout_errors``; they are reported to
        :class:`~tinker_cookbook.rl.rollouts.RolloutErrorCounter`.  An exception
        raised here is a group-level error: it fails the run, or skips the group
        when the caller sets ``catch_group_errors``.

        Args:
            policy (TokenCompleter): The token-level policy for this rollout group
                (in training and eval loops, a
                :class:`~tinker_cookbook.completers.TinkerTokenCompleter`).

        Returns:
            TrajectoryGroup: The completed trajectories, final group rewards,
                per-trajectory metrics, and any captured rollout errors.
        """
        pass

    async def cleanup(self) -> None:
        """Clean up resources allocated during :meth:`run`.

        Called after the group rollout finishes, regardless of success, failure,
        or task cancellation.  Override this to release expensive resources like
        cloud sandboxes, remote browsers, etc.

        Default is a no-op. Implementations should be idempotent (safe to
        call multiple times) and handle exceptions internally, as `do_group_rollout`
        does not catch exceptions from this method.
        """
        pass

    def logging_tags(self) -> list[str]:
        """Return tags used to aggregate metrics in training logs.

        Tags let the training loop group metrics (rewards, episode lengths,
        etc.) by environment type.  Return a short list of names at different
        levels of granularity.

        Returns:
            list[str]: Tag strings for this rollout group.  Default is
                an empty list.

        Example::

            def logging_tags(self) -> list[str]:
                return ["gsm", "math", "rlvr"]
        """
        return []


class EnvGroupBuilder(RolloutLoop):
    """
    Builds a group of environments. The group will be used in the following way:

    - Algorithms like GRPO will center rewards across the group.
    - The reward function (compute_group_rewards) has access to the trajectories from the
      whole group, even though many reward functions will evaluate each one independently.

      - For example, this enables us to use pairwise reward models that look at a pair of
        trajectories at a time. With such a reward model, we effectively have a multi-agent
        environment, where the agents are playing a zero-sum game.

    Groups can be used in two ways, in practice:

    - To define a multi-agent environment
    - As a part of the *algorithm* (e.g. GRPO), when dealing with single-agent tasks.

    **Picklability:** Implementations must be pickleable (via standard ``pickle``) to support
    distributed rollout execution where builders are serialized and sent to remote workers.
    Avoid storing live network connections, file handles, or other unpickleable objects as
    fields. Use ``get_renderer()`` to create Renderers (which are automatically pickle-safe).
    Store configuration strings (model names, connection params) and construct heavy objects
    in ``make_envs()`` when possible. See ``HarborEnvGroupBuilder`` for a reference
    implementation of the lazy-construction pattern.
    """

    @abstractmethod
    async def make_envs(self) -> Sequence[Env]:
        """Create the environments for this group.

        Returns:
            Sequence[Env]: The environments to run rollouts in.
        """
        pass

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        """Compute a final reward for each trajectory that depends on the whole group.

        This is called after all rollouts in the group complete.  The total
        reward for each trajectory is the sum of the per-timestep rewards
        (from :meth:`Env.step`) plus the final group reward returned here.

        Override this when the reward depends on comparing trajectories within
        the group (e.g., pairwise reward models).  The default implementation
        returns ``(0.0, {})`` for every trajectory, so only per-timestep
        rewards are used.

        Args:
            trajectory_group (list[Trajectory]): The completed trajectories,
                one per environment in the group.
            env_group (Sequence[Env]): The corresponding environments (same
                order as ``trajectory_group``).

        Returns:
            list[tuple[float, Metrics]]: A list of ``(reward, metrics)`` pairs,
                one per trajectory.  The reward is added to the per-timestep
                total; the metrics dict is merged into training logs.
        """
        return [(0.0, {}) for _ in trajectory_group]

    def rollout_strategy(self) -> "RolloutStrategy | None":
        """How this group's trajectories are collected (error handling, retries).

        Override to return a
        :class:`~tinker_cookbook.rl.rollout_strategy.RolloutStrategy` such as
        ``RetryOnFailure(max_retries=3)`` or ``MinViableGroup()``.  To set one
        on an existing builder without subclassing, use
        :func:`~tinker_cookbook.rl.rollout_settings.with_rollout_settings`.

        Returns:
            RolloutStrategy | None: The strategy for this group.  ``None``
                (the default) leaves the choice to the caller: the RL training
                loop uses the model's default strategy, and a direct
                ``do_group_rollout`` call uses ``FailFast``.
        """
        return None

    def termination_policy(self) -> "TerminationRewardPolicy | None":
        """Stop-reason-keyed reward semantics applied when this group is graded.

        Override to return a
        :class:`~tinker_cookbook.rl.rollout_limits.TerminationRewardPolicy`,
        for example ``agentic().termination`` to clamp limit-stopped
        trajectories to ``min(reward, 0.0)``.

        Returns:
            TerminationRewardPolicy | None: The policy for this group.
                ``None`` (the default) leaves the choice to the caller: the RL
                training loop uses the model's default policy, and a direct
                ``do_group_rollout`` call leaves rewards untouched.  To turn
                off a model default, return ``TerminationRewardPolicy()``.
        """
        return None

    async def run(self, policy: TokenCompleter) -> "TrajectoryGroup":
        """Create this group's envs, roll them out, and grade the group.

        Collects trajectories with :meth:`rollout_strategy` (fail-fast when
        unset), calls :meth:`compute_group_rewards`, and applies
        :meth:`termination_policy`.  Subclasses implement :meth:`make_envs` and
        :meth:`compute_group_rewards` rather than overriding this method.
        """
        # Imported here because rollouts.py imports this module.
        from tinker_cookbook.rl.rollouts import _run_env_group_rollout

        return await _run_env_group_rollout(self, policy)


@dataclass
class TrajectoryGroup:
    """A group of trajectories produced by one :class:`RolloutLoop`.

    Returned by :meth:`RolloutLoop.run` (for an :class:`EnvGroupBuilder`, after
    running all environments in a group and computing group rewards).  This is
    the primary data structure consumed by RL training algorithms.

    The ``_G`` suffix follows the project convention for tensors/lists indexed
    over the group dimension.

    Attributes:
        trajectories_G (list[Trajectory]): One trajectory per environment in
            the group.
        final_rewards_G (list[float]): Group-level rewards, one per
            trajectory (for an :class:`EnvGroupBuilder`, computed by
            :meth:`EnvGroupBuilder.compute_group_rewards`).
        metrics_G (list[Metrics]): Group-level metrics dicts, one per
            trajectory.
        rollout_errors (list[RolloutError]): Errors the rollout loop
            tolerated (for an :class:`EnvGroupBuilder`, those absorbed by an
            error-tolerant strategy).  Empty list means no errors.
        num_missing_trajectories (int): Requested trajectories still missing
            after retries. A custom loop returning a partial group should set
            this for evaluation. The default treats the group as complete.
    """

    trajectories_G: list[Trajectory]
    final_rewards_G: list[float]  # computed by the RolloutLoop, looking at whole group
    metrics_G: list[Metrics]

    # Error tracking — populated by RolloutLoop.run() with the trajectory errors it
    # tolerated. Empty list means no trajectory errors occurred.
    rollout_errors: list[RolloutError] = field(default_factory=list)
    num_missing_trajectories: int = field(default=0, kw_only=True)

    def get_total_rewards(self) -> list[float]:
        """Get the total reward (return) for each trajectory in the group.

        The total reward is the sum of the per-timestep rewards (from
        :meth:`Env.step`) plus the final group reward (``final_rewards_G``;
        for an :class:`EnvGroupBuilder`, from
        :meth:`EnvGroupBuilder.compute_group_rewards`).

        Returns:
            list[float]: Total rewards, one per trajectory in the group.
        """
        return [
            sum(transition.reward for transition in trajectory.transitions) + final_reward
            for trajectory, final_reward in safezip(self.trajectories_G, self.final_rewards_G)
        ]


class RLDataset(ABC):
    """A dataset that produces batches of :class:`RolloutLoop` instances.

    Most datasets return :class:`EnvGroupBuilder` instances, which are
    :class:`RolloutLoop` subclasses.

    This is the primary dataset interface consumed by RL training loops.
    Implementations must define :meth:`get_batch` and :meth:`__len__`.

    Example::

        class MyDataset(RLDataset):
            def __init__(self, builders: list[EnvGroupBuilder], batch_size: int):
                self.builders = builders
                self.batch_size = batch_size

            def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
                start = index * self.batch_size
                return self.builders[start : start + self.batch_size]

            def __len__(self) -> int:
                return len(self.builders) // self.batch_size
    """

    @abstractmethod
    def get_batch(self, index: int) -> Sequence[RolloutLoop]:
        """Return a batch of rollout loops at the given index.

        Args:
            index (int): The batch index (``0 <= index < len(self)``).

        Returns:
            Sequence[RolloutLoop]: The rollout loops for
                this batch.
        """
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of batches in the dataset.

        Returns:
            int: Total number of batches available.
        """
        pass


@chz.chz
class RLDatasetBuilder:
    """Abstract builder that constructs training and optional test RL datasets.

    Subclasses are ``chz`` dataclasses whose fields capture the configuration
    needed to build the datasets (e.g., data paths, group sizes, renderer
    names).  The builder is called once at the start of training.

    Implementations must be decorated with ``@chz.chz`` so they can be
    serialized and configured via the ``chz`` CLI.
    """

    def get_renderer_name(self) -> str | None:
        """Return the renderer name configured on this builder, if any.

        Defaults to ``self.renderer_name`` when the subclass defines a ``str``
        attribute with that name, and ``None`` otherwise. Subclasses that store
        their renderer name under another field may override this method.
        """
        renderer_name = getattr(self, "renderer_name", None)
        return renderer_name if isinstance(renderer_name, str) else None

    @abstractmethod
    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        """Build the training dataset and an optional test dataset.

        Returns:
            tuple[RLDataset, RLDataset | None]: A two-element tuple where the
                first element is the training dataset and the second is an
                optional test dataset (``None`` if no test set is needed).
        """
        pass
