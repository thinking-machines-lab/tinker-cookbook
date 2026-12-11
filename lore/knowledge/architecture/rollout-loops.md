---
title: Rollout loops
tags: [architecture, rl, rollouts]
---

# Rollout loops

How the RL training loop ([`tinker_cookbook/rl/train.py`](../../../tinker_cookbook/rl/train.py))
turns one item of an `RLDataset` batch into a `TrajectoryGroup`, why
[`RolloutLoop`](../../../tinker_cookbook/rl/types.py) is the parent of
[`EnvGroupBuilder`](../../../tinker_cookbook/rl/types.py), and how an `EnvGroupBuilder` carries
its own rollout strategy and termination policy.

## Two ways to produce a `TrajectoryGroup`

`RLDataset.get_batch()` returns a `Sequence[RolloutLoop]`. A `RolloutLoop` has one abstract
method, `run(policy)`, which returns the graded `TrajectoryGroup` for one group, plus
`cleanup()` and `logging_tags()` with no-op defaults. There are two kinds of implementation:

- `EnvGroupBuilder(RolloutLoop)` covers step-by-step Python `Env` episodes. Subclasses
  implement `make_envs()` and optionally `compute_group_rewards()`. `EnvGroupBuilder.run()`
  collects trajectories with the builder's `rollout_strategy()`, grades the group with
  `compute_group_rewards()`, and applies the builder's `termination_policy()`.
- A direct `RolloutLoop` subclass covers runners that drive the whole multi-turn episode
  loop and the grading themselves, such as a sandboxed coding agent or an external rollout
  server. It receives the `TokenCompleter` for the current sampling client and returns a
  finished `TrajectoryGroup`.

Because `EnvGroupBuilder` is a subclass, every existing dataset that returns
`Sequence[EnvGroupBuilder]` already satisfies `RLDataset.get_batch()`, and the training loop,
evaluators, and dataset wrappers hold a single type. A batch can mix both kinds, for example
through [`InterleavedRLDatasetBuilder`](../../../tinker_cookbook/rl/interleaved.py).

## Why `run()` takes only the policy

`RolloutLoop` does not mention `RolloutStrategy` or `TerminationRewardPolicy`. Both are written
for Python `Env` rollouts:

- A [`RolloutStrategy`](../../../tinker_cookbook/rl/rollout_strategy.py) decides how a group's
  trajectories are collected: `FailFast` raises on the first error, `RetryOnFailure` retries
  failed trajectories with fresh envs, and `MinViableGroup` keeps a partial group above a
  floor. It calls `make_envs()` to do so. A runner that owns its episodes has no `Env` objects
  to hand to a strategy, and already has its own retry lifecycle.
- A [`TerminationRewardPolicy`](../../../tinker_cookbook/rl/rollout_limits.py) wraps the
  `compute_group_rewards()` call (grader timeout, skip-grading) and clamps limit-stopped
  trajectories to `min(reward, 0.0)`. A runner that grades inside its own loop has no
  separate grading call to bound, and decides for itself how a trajectory that hit a limit
  is rewarded.

So those two settings live on `EnvGroupBuilder`, and the parent type's contract is only
"given the model being trained, return one graded group". An external runner cannot be
handed settings it would have to ignore.

Before `RolloutLoop` existed, the only way to run such a runner through the training loop
was to stub `make_envs()` and pass a custom `RolloutStrategy` for the whole run. That
applied the runner to every item of every batch, so a dataset could not mix external groups
with Python `Env` groups.

## What `do_group_rollout()` does for every loop

[`do_group_rollout()`](../../../tinker_cookbook/rl/rollouts.py) is the single entry point. It
calls `rollout_loop.run(policy)` without looking at what kind of loop it is, and then does the
work that does not depend on how the group was produced:

- It checks that `trajectories_G`, `final_rewards_G`, and `metrics_G` have equal lengths.
- It records per-trajectory details in logtree.
- It runs `cleanup()` in a shielded `finally` block, so sandboxes and remote jobs are released
  on success, on error, and when the rollout task is cancelled.

Everything layered on `do_group_rollout()` therefore behaves the same for both kinds:
constant-reward filtering and cross-process dispatch in
`do_group_rollout_and_filter_constant_reward()`, `RolloutErrorCounter`,
[`RLTestSetEvaluator`](../../../tinker_cookbook/rl/metric_util.py), and the sync and async
training loops. Rollout loops are pickled for cross-process dispatch, so both kinds keep
configuration in fields and construct clients inside `run()` or `make_envs()`.

## Rollout settings on `EnvGroupBuilder`

`EnvGroupBuilder` has two non-abstract methods, `rollout_strategy()` and
`termination_policy()`. Because `run()` reads them from the builder itself, a group runs the
same way whether it is rolled out in the training loop, in an evaluator, or in a worker
process that received the pickled builder, and a dataset that mixes kinds of tasks (say,
sandboxed tool use and single-turn questions) can give each kind its own settings.

Before this, the two settings were arguments threaded from `train.Config` through each
training loop, the evaluator, and the cross-process rollout task into `do_group_rollout()`,
so one run could only have one of each.

They are methods rather than fields so that existing `@dataclass`, `@chz.chz`, and plain
subclasses keep their constructors. A builder class overrides them:

```python
class SandboxGroupBuilder(EnvGroupBuilder):
    def rollout_strategy(self) -> RolloutStrategy:
        return RetryOnFailure(max_retries=3)

    def termination_policy(self) -> TerminationRewardPolicy:
        return agentic().termination
```

[`with_rollout_settings(builder, strategy=..., termination=...)`](../../../tinker_cookbook/rl/rollout_settings.py)
does the same for an existing builder without subclassing it. It returns a pickleable builder
that delegates everything else to the original, forwards attribute reads to it, and keeps the
original's value for any setting passed as `None`.

### Unset versus opted out

Both methods return `None` by default, which means "not set here". `None` is different from
an explicit choice:

| A builder returns | Meaning |
| --- | --- |
| `None` from `rollout_strategy()` | Not set. The training loop fills in the model default; a direct `do_group_rollout()` call runs `FailFast`. |
| `FailFast()` | Explicitly fail fast, even on a model whose default is `MinViableGroup`. |
| `None` from `termination_policy()` | Not set. The training loop fills in the model default; a direct `do_group_rollout()` call leaves rewards untouched. |
| `TerminationRewardPolicy()` | Explicitly no reward adjustment, even on a model whose default has one. |

### Model defaults

`thinkingmachines/Inkling*` models default to `MinViableGroup` and the `agentic()` termination
policy; the base model `Inkling-2-Mini-Base` and all other models default to `FailFast` and no termination policy. `main()` applies these
once, where it builds the datasets, with
[`with_default_rollout_settings(dataset, ...)`](../../../tinker_cookbook/rl/rollout_settings.py).
That wrapper fills in only the settings an `EnvGroupBuilder` leaves as `None`, one setting at a
time, so a builder that sets just a termination policy still gets the model's default
strategy. Any other `RolloutLoop` in the dataset is passed through untouched. The training
loops themselves pass no strategy or termination policy.

A strategy filled in this way is recorded on the builder like one it chose itself, so
`with_default_rollout_settings(dataset, strategy=FailFast())` keeps its builders fail-fast
even if the result is later wrapped with a different default.

## Errors

A loop can record failures it tolerated on `TrajectoryGroup.rollout_errors` (for an
`EnvGroupBuilder`, the ones its strategy absorbed). The training loops always count them with
`RolloutErrorCounter` and log them as `rollout_errors/*` metrics.

An exception raised from `run()` is a group-level error. Whether it fails the run or skips the
group is a property of the caller, not of the loop: one failed group is tolerable in a long
training run and usually not in a small script. It is the `catch_group_errors` flag on
`do_group_rollout_and_filter_constant_reward`, `RLTestSetEvaluator`, and `train.Config`, and
it applies to every kind of loop. `Config.catch_group_errors=None` follows the model's default
strategy (skip for `thinkingmachines/Inkling*` models except the base model `Inkling-2-Mini-Base`, fail otherwise). A group whose strategy ran
out of retries (`AllTrajectoriesFailedError`) is skipped either way. A group dropped by the
constant-reward filter is not counted as a skipped group.

## Deprecated call-site arguments

These still work and emit a `DeprecationWarning` until they are removed in 0.9.0:

| Deprecated | Replacement |
| --- | --- |
| `do_group_rollout(..., strategy=, termination=)` | the builder's `rollout_strategy()` / `termination_policy()` |
| `do_group_rollout_and_filter_constant_reward(..., strategy=, termination=)` | the builder's methods, plus `catch_group_errors=` |
| `RLTestSetEvaluator(..., strategy=)` | the builders' `rollout_strategy()`, plus `catch_group_errors=` |
| `Config.rollout_error_tolerance` | the builders' `rollout_strategy()`, plus `Config.catch_group_errors` |
| `Config.termination` | the builders' `termination_policy()` |
| `Config.effective_rollout_strategy()` / `Config.effective_termination()` | `default_rollout_strategy_for_model()` / `default_rollout_config_for_model().termination` |
| `metric_util.dataset_to_env_group_builders()` | `metric_util.dataset_to_rollout_loops()` |

The per-call arguments override the builder's own settings, as they did before, and raise
`TypeError` when used with a `RolloutLoop` that is not an `EnvGroupBuilder`, since they could
not take effect. The two `Config` fields act as the default for builders that set nothing,
taking the place of the model default; a builder's own setting wins over them.

## Naming

Values that can be any `RolloutLoop` are named `rollout_loop` / `rollout_loops_P`
(`do_group_rollout`, `WrappedTrajectoryGroup.rollout_loop`, `RLTestSetEvaluator.rollout_loops_P`,
`metric_util.dataset_to_rollout_loops`). `env_group_builder` is kept where the value is known
to be an `EnvGroupBuilder`, such as `RolloutStrategy.execute(env_group_builder, policy)`.
