<h1 align="center">Tinker Cookbook</h1>
<div align="center">
  <img src="assets/tinker-cover.png" width="60%" />
</div>

<div align="center">

[![pytest](https://github.com/thinking-machines-lab/tinker-cookbook/actions/workflows/pytest.yaml/badge.svg)](https://github.com/thinking-machines-lab/tinker-cookbook/actions/workflows/pytest.yaml)
[![pyright](https://github.com/thinking-machines-lab/tinker-cookbook/actions/workflows/pyright.yaml/badge.svg)](https://github.com/thinking-machines-lab/tinker-cookbook/actions/workflows/pyright.yaml)
[![smoke-test-recipes](https://github.com/thinking-machines-lab/tinker-cookbook/actions/workflows/smoke-test-recipes.yaml/badge.svg)](https://github.com/thinking-machines-lab/tinker-cookbook/actions/workflows/smoke-test-recipes.yaml)
[![PyPI](https://img.shields.io/pypi/v/tinker-cookbook)](https://pypi.org/project/tinker-cookbook/)

</div>

We provide two libraries for the broader community to customize their language models: `tinker` and `tinker-cookbook`.

- `tinker` is a training SDK for researchers and developers to fine-tune language models. You send API requests to us and we handle the complexities of distributed training.
- `tinker-cookbook` includes realistic examples of fine-tuning language models. It builds on the Tinker API and provides common abstractions to fine-tune language models.

## Installation

1. Sign up for Tinker [here](https://auth.thinkingmachines.ai/sign-up).
2. Once you have access, create an API key from the [console](https://tinker-console.thinkingmachines.ai) and export it as environment variable `TINKER_API_KEY`.
3. Install `tinker-cookbook` (includes the `tinker` SDK as a dependency):
   ```bash
   # Latest stable release from PyPI
   uv pip install tinker-cookbook

   # Or install the nightly build
   uv pip install 'tinker-cookbook @ git+https://github.com/thinking-machines-lab/tinker-cookbook.git@nightly'
   ```

## Using Inkling models

Inkling is Thinking Machines Lab's model family tailored for Tinker:
general-purpose models that can code, reason, and call tools. Inkling is also
natively multimodal. Every Inkling model shares the same rendering path and
reasoning-effort interface. Tinker Cookbook supports sampling and post-training
every Inkling model through the standalone `tml-renderers` library, included in
the default installation together with the required `torch>=2.10`.

Pass one of `thinkingmachines/Inkling-2-Small`,
`thinkingmachines/Inkling-2-Mini`, or `thinkingmachines/Inkling-Small` as
`model_name=` anywhere the cookbook accepts
a model name. The tokenizer depends on the model, so always get it from the model
name. Without a `renderer` argument, the cookbook uses the model's default renderer,
`renderers.Inkling2()` or `renderers.Inkling()`. These constructors default to thinking
effort `0.9`.

All Inkling models support [controllable reasoning effort](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/)
and multimodal [image](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/images/)
inputs. Inkling-Small also accepts
[audio](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/audio/) inputs.
See the [Inkling documentation](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/)
for setup and usage details, and
[Models & Pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/) for
per-model context lengths and pricing.

## Tinker

Here we introduce a few Tinker primitives — the basic components to fine-tune LLMs (see the [quickstart guide](https://tinker-docs.thinkingmachines.ai/tinker/quickstart/) for more details):

```python
import tinker
service_client = tinker.ServiceClient()
training_client = service_client.create_lora_training_client(
  base_model="Qwen/Qwen3.5-9B", rank=32,
).result()
training_client.forward_backward(...)
training_client.optim_step(...)
training_client.save_state(...)
resumed_client = service_client.create_training_client_from_state(...).result()

sampling_client = training_client.save_weights_and_get_sampling_client().result()
sampling_client.sample(...)
```

See [tinker_cookbook/recipes/sl_loop.py](tinker_cookbook/recipes/sl_loop.py) and [tinker_cookbook/recipes/rl_loop.py](tinker_cookbook/recipes/rl_loop.py) for minimal examples of using these primitives to fine-tune LLMs.

### Tutorials

New to Tinker? The [`tutorials/`](tutorials/) directory contains 20+ progressive [marimo](https://marimo.io/) notebooks that walk through core concepts — rendering, loss functions, completers, weight management — and advanced topics such as custom RL environments, DPO, RLHF, and weight export. Run any tutorial with `marimo edit tutorials/101_hello_tinker.py`. See the [tutorials README](tutorials/README.md) for the full list, or browse rendered versions on the [Tinker docs site](https://tinker-docs.thinkingmachines.ai/tutorials).

To export and download trained weights:
```python
from tinker_cookbook import weights

export = training_client.save_weights_external(name="export").result()
weights.download(tinker_path=export.path, output_dir="model-checkpoint")
```

### Tinker Cookbook

Besides these primitives, we also offer **Tinker Cookbook** (a.k.a. this repo), a library of a wide range of abstractions to help you customize training environments.
[`tinker_cookbook/recipes/sl_basic.py`](tinker_cookbook/recipes/sl_basic.py) and [`tinker_cookbook/recipes/rl_basic.py`](tinker_cookbook/recipes/rl_basic.py) contain minimal examples to configure supervised learning and reinforcement learning.

We also include more complete examples in the [`tinker_cookbook/recipes/`](tinker_cookbook/recipes/) folder:
- **[Chat SFT](tinker_cookbook/recipes/chat_sl/)**: supervised fine-tuning on conversational datasets (e.g., Tulu3).
- **[Math RL](tinker_cookbook/recipes/math_rl/)**: reinforcement learning for mathematical reasoning with verifiable rewards.
- **[Code RL](tinker_cookbook/recipes/code_rl/)**: RL on competitive programming with sandboxed code execution (DeepCoder replication).
- **[Preference learning](tinker_cookbook/recipes/preference/)**: DPO and a three-stage RLHF pipeline (SFT, reward model, RL).
- **[Distillation](tinker_cookbook/recipes/distillation/)**: on-policy and off-policy knowledge distillation with single- and multi-teacher configurations.
- **[Tool use](tinker_cookbook/recipes/search_tool/)**: RL for retrieval-augmented generation (Search-R1 replication).
- **[Multi-agent](tinker_cookbook/recipes/multiplayer_rl/)**: multi-agent RL with self-play and cross-play.
- **[Audio](tinker_cookbook/recipes/audio/)**: SFT and RL for Inkling audio inputs, including speech recognition and speaking-style classification.
- **[VLM image classification](tinker_cookbook/recipes/vlm_classifier/)**: supervised training and evaluation for vision-language models.

The [recipes README](tinker_cookbook/recipes/README.md) covers all available recipes, including Harbor RL, rubric-based grading, VLM classification, and SDFT. Each recipe includes a `README.md` with implementation details, launch commands, and expected results.

### Evaluation (experimental)

Tinker Cookbook includes a [benchmark framework](tinker_cookbook/eval/) for evaluating trained models:

```python
from tinker_cookbook import cli_utils
from tinker_cookbook.eval.benchmarks import run_benchmarks, BenchmarkConfig

results = await run_benchmarks(
    ["gsm8k", "mmlu_pro", "ifeval"],
    sampling_client, renderer,
    BenchmarkConfig(save_dir=cli_utils.runs_path("evals", "step500")),
)
```

The framework currently supports 12 benchmarks (GSM8K, MATH-500, MMLU-Pro, MMLU-Redux, GPQA, IFEval, MBPP, C-Eval, SuperGPQA, IFBench, AIME 2025, AIME 2026) with verified scores against published results, plus experimental benchmarks such as LiveCodeBench, Terminal Bench, and SWE-bench. Benchmarks can also serve as inline training evaluators via `BenchmarkEvaluator`.

**Note:** Benchmark scores are sensitive to evaluation configuration — system prompts, `max_tokens`, temperature, and timeout settings can shift results significantly. We document our exact settings alongside all reported scores. This framework is under active development; feedback and contributions are welcome. See the [eval README](tinker_cookbook/eval/README.md) for verified scores, configuration details, and instructions for adding new benchmarks.

### Documentation

For the full Tinker documentation, visit [tinker-docs.thinkingmachines.ai](https://tinker-docs.thinkingmachines.ai).

### Utilities

Tinker Cookbook also provides reusable building blocks:
- [`parsing`](tinker_cookbook/parsing.py) — `parse_reply` turns tokens sampled with a `tml-renderers` renderer into a message; `finished_parts` and `decoded_reply` read a reply that does not parse
- [`renderers`](tinker_cookbook/renderers/) — deprecated: the old renderer API, to be removed in a future release. Use `tml-renderers`.
- [`hyperparam_utils`](tinker_cookbook/hyperparam_utils.py) — calibrated per-model LoRA learning rates and LoRA parameter counts
- [`eval`](tinker_cookbook/eval/) — benchmark framework and inline training evaluators (see [Evaluation](#evaluation-experimental) above)

### Validate a bounded training run

Before a larger launch, you can run a recipe with a small `max_steps` value and validate the
artifacts it produced. The training command uses Tinker capacity. The validation command is
read-only and does not call the Tinker API.

```bash
TINKER_CANARY_LOG="$(mktemp -d)"
uv run python -m tinker_cookbook.recipes.sl_loop \
  log_path="$TINKER_CANARY_LOG" batch_size=4 max_steps=1
uv run python -m tinker_cookbook.preflight "$TINKER_CANARY_LOG" \
  --metric train_mean_nll --sampler-checkpoint --minimum-step 0
```

Preflight exits with a nonzero status when metric records are missing, a required metric is not
numeric and finite, a requested minimum step is absent, or a required final checkpoint record does
not contain a non-empty `tinker://`-prefixed string. The recipe smoke harness can also capture record
counts and a digest before resume. It rejects changed or truncated history and validates only the
records added by the resumed run. A pass confirms only the declared shape and progress of the
selected local records. It does not load a checkpoint, validate model quality, enforce a later launch,
or prove large-run capacity.

## Claude Code Skills

Tinker Cookbook ships with [Claude Code skills](https://docs.anthropic.com/en/docs/claude-code/skills) that teach Claude how to use the Tinker API. Install them so Claude can help you write training code in any project:

```
/plugin marketplace add thinking-machines-lab/tinker-cookbook
```

Then install the **tinker** plugin from the Discover tab (`/plugin` → Discover). Once installed, four skills are available:

| Command | What it does |
|---|---|
| `/tinker:research` | Plan and run post-training experiments — SFT, RL, DPO, distillation, evaluation, hyperparameters, model selection, and more |
| `/tinker:debug` | Diagnose slow training, hangs, output mismatches, renderer issues, and errors |
| `/tinker:rollout-ui` | Build rollout viewers with messages, tool calls, provenance, aligned comparisons, and accessible diffs; link to W&B for metrics |
| `/tinker:inkling` | Work with all Inkling models — thinking effort, rendering, post-training, evaluation, and multimodal input |

Skills also trigger automatically based on context — ask Claude to "set up SFT training" and it will load the right skill without a slash command. Skills update automatically when the repo is updated.

## Development Setup

```bash
uv sync --extra dev
pre-commit install
```

This installs dev dependencies and registers pre-commit hooks that run `ruff` formatting and linting on every commit. CI enforces these checks on all pull requests.

## Contributing

This project is built in the spirit of open science and collaborative development. We believe that the best tools emerge through community involvement and shared learning.

We welcome PR contributions after our private beta is over. If you have any feedback, please email us at tinker@thinkingmachines.ai.

## Citation
If you use Tinker for your research, please cite it as:
```
Thinking Machines Lab, 2026. Tinker. https://thinkingmachines.ai/tinker/.
```

Or use this BibTeX citation:
```
@misc{tml2026tinker,
  author = {Thinking Machines Lab},
  title = {Tinker},
  year = {2026},
  url = {https://thinkingmachines.ai/tinker/},
}
```
