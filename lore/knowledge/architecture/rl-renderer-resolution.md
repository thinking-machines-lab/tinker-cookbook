---
title: RL renderer resolution
tags: [architecture, rl, renderers]
---

# RL renderer resolution

How the RL training loop ([`tinker_cookbook/rl/train.py`](../../../tinker_cookbook/rl/train.py))
resolves `renderer_name` across `Config` and
[`RLDatasetBuilder`](../../../tinker_cookbook/rl/types.py) for run metadata, model-renderer
compatibility warnings, and checkpoint validation.

## Why `renderer_name` lives on `RLDatasetBuilder`

Dataset builders own environment construction and prompt rendering, so most RL recipes and
external builders carry their renderer configuration as a pickleable string on the
`RLDatasetBuilder` subclass (typically `renderer_name: str | None`). Keeping that
configuration on the builder rather than moving it solely onto `rl.train.Config` preserves
the existing `RLDatasetBuilder` contract and accommodates builders whose rendering setup
does not map to a single standard field, such as
[`PairwisePreferenceRLDatasetBuilder`](../../../tinker_cookbook/rl/preference_envs.py)
(`policy_renderer_name`) or
[`InterleavedRLDatasetBuilder`](../../../tinker_cookbook/rl/interleaved.py) (which blends
multiple source builders).

## How `RLDatasetBuilder.get_renderer_name()` works

[`RLDatasetBuilder.get_renderer_name()`](../../../tinker_cookbook/rl/types.py) returns
`self.renderer_name` when the subclass defines a `str` attribute with that name, and
`None` otherwise. Using a method rather than adding a `renderer_name` field to the
`@chz.chz` base class avoids field-ordering and default conflicts on existing subclasses
and avoids exposing an unused CLI field on builders that do not configure a renderer.
Subclasses with non-standard or aggregated renderers override `get_renderer_name()`:

- `PairwisePreferenceRLDatasetBuilder` returns `self.policy_renderer_name`.
- `InterleavedRLDatasetBuilder` returns the shared renderer name when all source builders
  agree, and `None` otherwise.

## Resolution and conflict checking in `Config.effective_renderer_name()`

The RL training loop resolves `renderer_name = config.effective_renderer_name()` during
startup validation in `main()` before setting up logging or creating a training client,
and passes the resolved value to `add_renderer_name_to_user_metadata()`,
`warn_if_renderer_not_recommended()`, and `check_renderer_name_for_checkpoint_async()`:

- When `Config.renderer_name` is `None`, the training loop falls back to
  `config.dataset_builder.get_renderer_name()` so recipes do not have to duplicate the
  renderer name on both objects.
- When both `Config.renderer_name` and `dataset_builder.get_renderer_name()` are set to
  different values, `effective_renderer_name()` raises `ConfigurationError` naming both
  values, preventing silent drift between the renderer recorded in checkpoint metadata and
  the renderer the dataset builder actually uses.
- When neither specifies a renderer, `effective_renderer_name()` returns `None` and the
  metadata, warning, and checkpoint-check consumers remain no-ops rather than guessing a
  default that could conflict with a custom renderer.
