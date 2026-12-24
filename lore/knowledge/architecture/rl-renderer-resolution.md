---
title: Renderer resolution
tags: [architecture, rl, renderers]
---

# Renderer resolution

The recipe's `main` picks one `tml_renderers` `Renderer` and passes it to the dataset
builder, for example as `ChatDatasetBuilderCommonConfig.renderer`. The builder renders the
data with it, and the training loops in
[`rl/train.py`](../../../tinker_cookbook/rl/train.py) and
[`supervised/train.py`](../../../tinker_cookbook/supervised/train.py) record it with
checkpoints. The trainer `Config` has no renderer field, so the recorded renderer is always
the one that rendered the data.

## How a recipe picks the renderer

The first of these that applies:

1. `renderer=` on the command line, for example
   `renderer=tml_renderers.renderers:Qwen35.disable_thinking`.
2. The recipe's own default, for example `renderers.Qwen35.disable_thinking()`.
3. `model_info.get_default_renderer(model_name)`.

A recipe or eval that loads a checkpoint calls `checkpoint_utils.resolve_renderer`
([`checkpoint_utils.py`](../../../tinker_cookbook/checkpoint_utils.py)):

1. `renderer`, when it is not `None`.
2. The renderer stored with the checkpoint. It raises `ConfigurationError` when that
   renderer's tokenizer is not the model's tokenizer.
3. `model_info.get_default_renderer(model_name)`.

## What the trainer records

At startup, each trainer calls `add_renderer_to_user_metadata`. It stores
`renderer.to_config()` as JSON under the `renderer_config` key of the run's
`user_metadata`. The renderer comes from the builder's `get_renderer()`:

| Builder | `get_renderer()` returns |
|---|---|
| `ChatDatasetBuilder` | `common_config.renderer` |
| `PairwisePreferenceRLDatasetBuilder` | `policy_renderer` |
| `InterleavedRLDatasetBuilder` | the renderer that all sources share, else `None` |
| A builder with no renderer | `None`, and the trainer stores nothing |

`get_renderer()` is abstract on `SupervisedDatasetBuilder` and `RLDatasetBuilder`. A custom
builder must override it. It returns `None` when the builder has no single renderer.

On a resume, and with `load_checkpoint_path`, the trainer calls
`check_renderer_for_checkpoint` (or its async form). It logs a warning when the stored
renderer is not equal to the builder's renderer. It does not raise.

A checkpoint from before renderer configs stores only a renderer name. `resolve_renderer`
raises `ConfigurationError`, and `get_renderer_from_checkpoint` returns `None`. To load
such a checkpoint, pass `renderer=`. If you do not know which renderer the checkpoint used,
pass `model_info.get_default_renderer(model_name)`.
