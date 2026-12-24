---
name: inkling
description: Sample, evaluate, and post-train any Inkling model, Thinking Machines Lab's model family built for Tinker. Use this skill whenever the user mentions Inkling, `thinkingmachines/Inkling`, tml-renderers, `renderers.Inkling` / `renderers.Inkling2`, or thinking/reasoning effort — and whenever they are choosing a model, building training data, running evals, setting up SFT or RL, handling parse errors, or working with audio or image inputs for an Inkling model. Inkling has requirements that differ from other Tinker models (mandatory effort conditioning, its own renderer and tokenizer, learning rates that differ a lot between the Inkling models), so load this skill before writing any Inkling code.
---

# Inkling

[Inkling](https://thinkingmachines.ai/inkling/) is Thinking Machines Lab's open-weight model family built for Tinker: general-purpose models that code, reason, and call tools. Inkling is also natively multimodal.

Every Inkling model is a Mixture-of-Experts transformer with variable thinking effort and well-rounded performance across a range of benchmarks.

| Model | Total / active parameters | Input |
|---|---|---|
| `thinkingmachines/Inkling-2-Small` | 594B / 17B | text, images |
| `thinkingmachines/Inkling-2-Mini` | 26B / 5B | text, images |
| `thinkingmachines/Inkling-Small` | 276B / 12B | text, images, audio |

See [Models & Pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/) for context lengths and prices.

All Inkling models share the effort interface. Inkling and Inkling-Small render with `renderers.Inkling`; the Inkling 2 models render with `renderers.Inkling2`. Moving between them is a change to the model name and, between Inkling and Inkling 2, to the renderer class, so benchmarking several on your own task is cheap. The tokenizer depends on the model: always pass the model name to `get_tokenizer`, and never reuse a tokenizer or a rendered dataset across models.

All Inkling models are offered as post-trained versions on Tinker: they arrive instruction-tuned and effort-conditioned, so treat them as starting points for further post-training — SFT, RL, distillation — rather than for continued pretraining. The exception is the base model `thinkingmachines/Inkling-2-Mini-Base`. Its default renderer is `renderers.Inkling2RoleColon()`, the role colon format that tml-renderers renders. It takes images but no thinking effort. See [Post-training from the base model](#post-training-from-the-base-model). The rest of this skill does not apply to it, except image input in [Audio and images](#audio-and-images).

Working with Inkling differs from other Tinker models in three ways, each covered below: every render needs a thinking-effort value, rendering and tokenization go through `tml-renderers` rather than a Hugging Face chat template, and the Inkling models want quite different learning rates from each other.

## Setup

Inkling renders through the standalone [`tml-renderers`](https://pypi.org/project/tml-renderers/) package, included in the default installation together with the required `torch>=2.10`.

Pass any model name from the table above anywhere the cookbook takes a model name. Every Inkling model is served in both short and long context. The cookbook selects the tokenizer from the model name, and `tinker_cookbook.model_info.get_default_renderer(model_name)` selects the model's default renderer. It removes a `:peft:` suffix before the lookup.

The model default is what a recipe uses when you omit `renderer`, and what `get_default_renderer` returns: `renderers.Inkling2()` for the Inkling 2 models, `renderers.Inkling()` for Inkling and Inkling-Small. Both constructors default to `effort=0.9` (`high`). `effort=None` writes no effort line.

To use another effort, build the renderer yourself:

```python
from tml_renderers import renderers

renderer = renderers.Inkling2(effort=0.99)  # Inkling-2-Small, Inkling-2-Mini
renderer = renderers.Inkling(effort=0.99)  # Inkling, Inkling-Small
```

Use the class that matches the model: the two classes use different tokenizers. A recipe takes the renderer on the command line, for example `renderer=tml_renderers.renderers:Inkling2 renderer.effort=0.99`. Never call `tokenizer.encode()` to build a prompt — the Inkling tokenizer adapter has no chat template, so raw encoding produces out-of-distribution tokens. The [Using Inkling guide](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/) is the canonical reference for setup and supported inputs.

## Thinking effort: set it everywhere

Inkling's flagship control is [continuous thinking effort](https://thinkingmachines.ai/news/introducing-inkling/#controllable-thinking-effort) — a finite scalar in `[0.0, 1.0)`. The renderer turns it into a `Thinking effort level` system message inserted before the first non-system message. **The model is post-trained with that message present**, so leaving it to chance means out-of-distribution behavior and unreliable eval numbers.

Rules:

- Use the same effort at sampling time *and* when building training data, and choose it deliberately.
- Do not write the effort system message yourself. The renderer owns it. When the renderer has an effort, an input that already has an effort message raises `ValueError`. This includes a system line that starts with `Thinking effort level:`.
- Effort and `max_tokens` are independent. Higher effort tends to produce longer traces, so raise the generation budget with it or responses truncate mid-thought.

### Preset values

These are the same scalars the [OpenAI-compatible API](https://tinker-docs.thinkingmachines.ai/tinker/compatible-apis/openai/) uses for its named `reasoning_effort` presets. Any finite value in `[0.0, 1.0)` works.

| Name | `none` | `minimal` | `low` | `medium` | `high` (default) | `xhigh` |
|---|---|---|---|---|---|---|
| Effort | `0.0` | `0.1` | `0.2` | `0.7` | `0.9` | `0.99` |

For evaluation: use `0.99` for maximum reasoning performance, `0.0` for benchmarks that do not need chain-of-thought, and sweep the middle for accuracy-versus-latency trade-offs — the [thinking-effort guide](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/) has effort-scaling results on selected benchmarks. Note that `effort=0.0` conditions the model toward no reasoning; it is not a hard constraint.

Think of effort as a general rollout-effort knob, not just a thinking-length knob. Even on tasks that need little reasoning, higher effort can produce more tool calls and more turns, which may help agentic environments.

## Sampling

```python
from tinker_cookbook.model_info import get_default_renderer
from tml_renderers import tinker as tml_tinker

from tinker_cookbook.messages import Message
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list

renderer = get_default_renderer("thinkingmachines/Inkling-2-Small")  # renderers.Inkling2(), effort 0.9
messages = [Message(role="user", content="Solve this problem step by step.")]
spans, parser = renderer.render_for_completion(tinker_messages_to_message_list(messages))
prompt = tml_tinker.token_spans_to_tinker_model_input(spans)
```

Sweep effort on your own task before committing to a value, with [`sample_reasoning.py`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/scripts/inkling/sample_reasoning.py):

```bash
python -m tinker_cookbook.scripts.inkling.sample_reasoning efforts='[0.0,0.2,0.7,0.9,0.99]'
```

Sample and run evals at `temperature=1.0`, which is what every script in `tinker_cookbook/scripts/inkling/` defaults to. Lowering it is not a substitute for lowering effort.

The Inkling renderers do not support assistant prefill — pass complete messages and let the model open its own turn. Always pass `renderer.stop()` in `SamplingParams`.

## Training data

Render supervised data at the same effort you will use at test time, so training tokens match sampling tokens exactly:

```python
from tinker_cookbook.messages import TrainOnWhat
from tinker_cookbook.supervised.data import build_supervised_examples

[(model_input, weights)] = build_supervised_examples(
    messages_with_response, renderer, TrainOnWhat.LAST_ASSISTANT_MESSAGE
)
```

We suggest picking **one** effort for the whole dataset and using it at test time too, leaning toward the higher end — `0.9` or `0.99` — unless your task genuinely does not need reasoning; mixed-effort training recipes are something we plan to share later. A dataset builder renders with the renderer you pass it (`ChatDatasetBuilderCommonConfig.renderer`). For another effort, pass a renderer built with that effort, for example `renderers.Inkling2(effort=0.99)`.

For custom training code built directly on the Tinker SDK and `tml-renderers`, `tml_renderers.get_default_renderer(model_name)` returns the model default. It takes the model name without a `:peft:` suffix. For another effort, build `tml_renderers.renderers.Inkling2(effort=...)` for the Inkling 2 models, or `Inkling(effort=...)` for Inkling and Inkling-Small. Its `render_for_completion`, `render_for_sft`, and `bridge_to_next_turn` then write the same effort message.

## Post-training

Inkling models can prefer substantially different learning rates across generations and scales. Use `hyperparam_utils.get_lr(model_name)` for a model-specific SFT starting point, then follow [Hyperparameter Selection](../research/references/hyperparams.md) for objective adjustments and model transfer. Don't reuse another model's LR unchanged; move it with `hyperparam_utils.transfer_lr`. Then sweep nearby LRs on your own task and setup.

- **Sweep learning rate and effort together over the first few RL steps.** We suggest doing this before committing to any long run. Start the LR sweep from the guide's conservative RL starting point, about `0.1 * get_lr(model_name)`, and include higher values too.
- **Watch entropy.** The cookbook logs `optim/entropy` each step. Healthy entropy means the model is still producing variance, which is what makes rewards differ within a group and keeps the model responsive to training.
- **Track all-fail and all-success groups.** Groups with uniform reward contribute no gradient — see the `remove_constant_reward_groups` option. If most groups are degenerate, we suggest adjusting task difficulty, group size, or effort.
- **Consider an SFT warm-start if RL is slow to move.** When your domain or output format sits far from the model's defaults, a short SFT phase on in-format data can reach a regime where RL hill-climbs more readily.

RL defaults are already tuned for Inkling in the cookbook: `thinkingmachines/Inkling*` models (except the base model `Inkling-2-Mini-Base`) default to the `agentic` rollout preset and the `MinViableGroup` rollout strategy (tool-backed rollouts shouldn't discard a whole group over one infrastructure failure). Override with an explicit `rollout_config`, or return a different strategy from your `EnvGroupBuilder.rollout_strategy()`, if your task is single-turn.

Inkling 2 Mini is a looped transformer, and the version on Tinker has a fixed loop count: its middle 12 layers always run three times for every token. LoRA trains one adapter per layer, shared by all three passes, so each looped layer's adapter is counted once in `get_lora_param_count` and learns from every pass.

## Evaluation

Evaluate through the cookbook sampling path, or through Tinker's [OpenAI-compatible](https://tinker-docs.thinkingmachines.ai/tinker/compatible-apis/openai/) or [Anthropic-compatible](https://tinker-docs.thinkingmachines.ai/tinker/compatible-apis/anthropic/) endpoints if your harness expects one of those interfaces. However you sample, set effort explicitly and record it alongside the score — an eval number without its effort value is not reproducible.

The two endpoints expose effort differently. The OpenAI endpoint takes `reasoning_effort` as either a named preset or a raw float, matching the table above. The Anthropic endpoint takes named levels only, through a Tinker-specific `output_config.effort` in `extra_body` — Anthropic's own `thinking.budget_tokens` is accepted for wire compatibility but ignored — and it does not accept audio input.

**Handle parse errors.** They occur during training, eval, and normal use, usually when a response is truncated mid-structure. Handle them however fits your pipeline; we suggest retrying recoverable errors with a corrective message that includes the parser error detail.

- Through the cookbook helpers: `parse_reply(parser, tokens)` raises `ValueError` when the reply does not parse. `finished_parts(renderer, tokens, error)` gives the readable parts of a reply that ended with its end token, with the parser's error text in `message["unparsed_tool_calls"]`. `decoded_reply(renderer, tokens)` gives the decoded tokens as the content of a cut-off reply.
- Through `tml-renderers` directly: catch the `ValueError` the parser raises and feed its string into the corrective message.

If malformed terminations are frequent, check `max_tokens` first — truncation at an unlucky cut point is the most common cause.

## Audio and images

All Inkling models accept [image](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/images/) input. Inkling-Small also accepts [audio](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/audio/) input. Encode media locally through `tml-renderers`; the renderer accepts raw bytes, a local path, or a base64 `data:` URI, and deliberately refuses remote URLs. Audio must be WAV, MP3, or FLAC, and non-WAV formats must supply `num_frames` and `sample_rate` together. Clean, adequately loud audio noticeably improves results.

```bash
python -m tinker_cookbook.scripts.inkling.sample_audio
python -m tinker_cookbook.scripts.inkling.sample_vision
```

Audio fine-tuning recipes (speech recognition, emotion plus transcription, medical ASR domain adaptation) live in `tinker_cookbook/recipes/audio/` and need `pip install 'tinker_cookbook[audio]'`.

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| Odd or off-distribution responses | Effort message missing (the renderer has `effort=None`) | Use the model default, or build the Inkling renderer with an `effort` |
| Eval scores that don't reproduce | Effort not recorded or not set | Pin and log the effort value for every eval run |
| Train/test mismatch after SFT | Data rendered at a different effort than sampling | Render training data with the effort you deploy at |
| Responses truncated mid-thought | `max_tokens` not scaled with effort | Raise the budget; high effort can need 16k+ tokens |
| `ModuleNotFoundError: tml_renderers` | Incomplete installation | Reinstall `tinker-cookbook` |
| `parse_reply` often raises | Truncated or unparseable output | Raise `max_tokens`; retry with a corrective message carrying the parse error |

## Post-training from the base model

`thinkingmachines/Inkling-2-Mini-Base` is pretrained only, with no post-training. Its default renderer is `renderers.Inkling2RoleColon()`.

Recipes that teach Mini-Base a chat format (`sl_basic`, `sl_loop`, `chat_sl`, the RLHF policy, tutorial 407, `off_policy_reasoning`) pass `renderers.Inkling2()` when the model is Mini-Base; the model default stays role colon.

- **What the renderer does:** `System:`, `User:` and `Assistant:` turns separated by blank lines, no BOS. An image renders in its place in the turn, with no tokens around it. Each assistant turn ends with `\n\nUser:`. The renderer never writes EOS; `<|endoftext|>` (199999) is only a fallback stop.
- **What it doesn't do:** tool calls, tool results, thinking or thinking effort. It refuses tools.
- **Building your own chat format:** add your own chat template and renderer for tool calls, effort or length conditioning, and any length penalty in RL. `<|endoftext|>` is the only special token used in pretraining, so the base model hasn't learned the chat special tokens of the post-trained Inklings (`<|message_user|>`, `<|end_message|>`, …). Their embeddings are semantically initialized, so a template that uses them starts from a good point, but SFT still has to teach them.
- **Parse caveats:** the model can write `\n\nSystem:` inside a reply, and a reply that starts with `\n\n` keeps it.

## Reference

Model and documentation:

- [Inkling](https://thinkingmachines.ai/inkling/) — model overview and capabilities
- [Introducing Inkling](https://thinkingmachines.ai/news/introducing-inkling/#controllable-thinking-effort) — announcement, including controllable thinking effort
- [Using Inkling](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/) — canonical setup and usage guide
- [Thinking effort](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/) — presets, sweeps, and effort-scaling results
- [Audio](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/audio/) and [Images](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/images/) — multimodal input requirements
- [Models & Pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/) — context lengths and pricing per model
- [OpenAI-compatible endpoint](https://tinker-docs.thinkingmachines.ai/tinker/compatible-apis/openai/) — `reasoning_effort` as a named preset or a raw float
- [Anthropic-compatible endpoint](https://tinker-docs.thinkingmachines.ai/tinker/compatible-apis/anthropic/) — point Claude Code or the Anthropic SDKs at a Tinker model; in beta, and no audio input

Packages and code:

- [`tml-renderers`](https://pypi.org/project/tml-renderers/) — the rendering library behind `renderers.Inkling` and `renderers.Inkling2`
- [`tinker-cookbook`](https://github.com/thinking-machines-lab/tinker-cookbook) — this repository
- [`sample_reasoning.py`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/scripts/inkling/sample_reasoning.py) — the effort sweep script
- `tinker_cookbook/model_info.py` — `get_default_renderer` (the model's default renderer)
- `tinker_cookbook/parsing.py` — `parse_reply`
- `tinker_cookbook/scripts/inkling/` — runnable sampling scripts for effort, audio, and images
- `tinker_cookbook/recipes/audio/` — audio SFT and RL recipes

For general post-training methodology use the `research` skill; for training or deployment triage use the `debug` skill.
