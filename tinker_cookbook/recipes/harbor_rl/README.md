# Harbor RL

RL training on Harbor formatted tasks (e.g., Terminal Bench 2.0) with sandboxed code execution. An agent gets a bash tool inside a sandboxed container, attempts a task, and receives reward based on test results.

## Train through Harbor Hub

[Harbor Hub](https://docs.harborframework.com/hosted-harbor/relay-inference) runs the sandboxes and relays each model turn back to your training loop, so one terminal is enough. Run these commands from the cookbook root with Python 3.12+.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[harbor]'

export TINKER_API_KEY="<your-tinker-api-key>"
export HARBOR_API_KEY="<your-harbor-hub-api-key>"
python -m tinker_cookbook.recipes.harbor_rl.train \
  harbor_hub=true \
  dataset=terminal-bench/terminal-bench-2 \
  model_name=Qwen/Qwen3.5-4B \
  groups_per_batch=8 group_size=4
```

`dataset` is the name of the dataset on Harbor Hub. The first run downloads its tasks into
Harbor's cache and later runs reuse them, so there is no separate download step. `dataset`
can also be a folder of tasks; see [Datasets](#datasets). Each training step runs 8 tasks
with 4 rollouts each, and training makes one pass over the dataset unless you set
`max_steps`.

Create the key in [Harbor Hub](https://docs.harborframework.com/hosted-harbor/api-key). Rollouts run
in that account's personal workspace. To run them in a team organization, with its credits and
concurrency limit, add `harbor_organization=<organization-name>`.

Harbor Hub looks up each task in its registry by the `name` in the task's `task.toml`, so
both the training and the eval tasks must be published there. The tasks of a dataset
named as above carry that name; a task without one, for example in a folder of tasks you
wrote, raises a `ValueError` before training starts. Jobs run the latest published version
of each task.
Harbor Hub also chooses the sandbox, so `harbor_environment` does not apply.

Some tasks need secrets in their sandbox or grader, such as an `OPENAI_API_KEY` for a simulated
user. Store each one with `harbor hub secrets add <NAME>`, adding `--org <organization-name>`
when you train with `harbor_organization`. Training checks this before the first step and
stops with the missing names.

The rest of the next section, from the captures to the diagram, applies to both setups.

## Train through your own Harbor server

Run these commands from the cookbook root with Python 3.12+. The training loop process and Harbor server can share a virtual environment. If you run them separately, the server needs access to the tasks at the same absolute paths as the training loop.

**Training loop setup**

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[harbor]'
```

**Terminal 1 — Start ngrok** and copy its HTTPS forwarding URL.

```bash
export NGROK_AUTHTOKEN="<your-ngrok-authtoken>"
ngrok http 127.0.0.1:8390
```

**Terminal 2 — Start Harbor** with the URL from terminal 1.

```bash
source .venv/bin/activate
uv pip install 'harbor[modal]>=0.26.0'
modal token new  # Skip if a Modal profile or MODAL_TOKEN_ID and MODAL_TOKEN_SECRET are configured
export HARBOR_API_KEY="<your-harbor-key>"
harbor serve --relay-url "https://<your-ngrok-domain>"
```

**Terminal 3 — Run the training loop.** Keep terminals 1 and 2 running. The training loop process starts the proxy and connector.

```bash
source .venv/bin/activate
export TINKER_API_KEY="<your-tinker-api-key>"
export HARBOR_API_KEY="<your-harbor-key>"  # Same value as terminal 2
python -m tinker_cookbook.recipes.harbor_rl.train \
  harbor_server_url=http://127.0.0.1:8390 \
  dataset=terminal-bench@2.0 \
  model_name=Qwen/Qwen3.5-4B \
  groups_per_batch=8 group_size=4
```

`terminal-bench@2.0` names the dataset in the Harbor registry. The first run downloads its
tasks into Harbor's cache under `~/.cache/harbor/tasks/`, and the Harbor server reads them
from there. Each training step submits one Harbor job per task, 8 at a time, with 4
rollouts each.

A Harbor Hub dataset name (`org/name`) does not work in this terminal: Harbor Hub is asked
with `HARBOR_API_KEY`, and it answers your own server's key with `401: Invalid credentials`.
To train on a Harbor Hub dataset here, download it in a terminal without that variable
(`harbor download <org>/<name>`) and pass the folder as `dataset`.

The training loop joins Harbor rewards to Tinker's sampled tokens and log probabilities
by rollout ID. Captures are stored under `<log_path>/capture`.

A rollout that fails before its first model turn, for example while its sandbox cannot
install the agent, is run again up to three times. A rollout that fails later is left out,
and its group still trains when at least 75% of the group finished.

By default, Harbor runs each rollout in a Modal sandbox, where the open-source
[`pi`](https://github.com/earendil-works/pi) agent works on the task and samples every
model turn from your Tinker model. Two options on the training command change this:

- `harbor_agent` selects the Harbor agent, for example `harbor_agent=claude-code`. The agent
  must support the Anthropic Messages API and a `max_turns` argument; Harbor rejects the job
  otherwise.
- `harbor_environment` selects the Harbor environment type, for example
  `harbor_environment=daytona`. Install it on the Harbor server in terminal 2 first (for
  example `uv pip install 'harbor[daytona]>=0.26.0'` plus that provider's credentials).

With `harbor_server_url` or `harbor_hub` set, Harbor runs the sandboxes, the agent's tools
and the grader. `sandbox_backend`, `sandbox_timeout`, `command_timeout`, `grader_timeout`, `max_trajectory_tokens`,
`max_generation_tokens`, `context_overflow_reward` and a custom `sandbox_factory` only apply
when you [run without a Harbor server](#run-without-a-harbor-server), so setting any of them
together with either one raises a `ValueError`.

```mermaid
sequenceDiagram
    participant L as Training loop
    participant H as Harbor server and relay
    participant A as Agent in sandbox
    participant C as Connector
    participant P as Capture proxy
    participant T as Tinker
    C->>H: Open session WebSocket
    L->>H: Submit job with session ID
    H->>A: Start rollouts
    par Each model turn
        A->>H: Send chat request
        H->>C: Forward request with rollout and request IDs
        C->>P: Send tagged chat request
        P->>T: Sample from prompt tokens
        T-->>P: Sampled tokens and logprobs
        P->>P: Store the turn under its rollout ID
        P-->>C: Decoded response
        C-->>H: Relay response
        H-->>A: Return response
    and While the job runs
        L->>H: Poll job status
    end
    L->>H: Fetch rollout summaries
    H-->>L: Rollout IDs and rewards
    L->>L: Match rewards to captured turns by rollout ID
    L->>T: Run training update
```

## Datasets

`dataset` on the training command takes any of these:

- A dataset on Harbor Hub, as `org/name` or `org/name@ref`, such as
  `terminal-bench/terminal-bench-2`.
- A dataset in the Harbor registry, as `name@version`, such as `swebench-verified@1.0`.
- A folder of tasks, one subfolder per task: a path such as `./my-tasks`, or a folder name
  under `~/.cache/harbor/tasks/`.

A folder is used when one exists. Otherwise Harbor downloads the named dataset into its
cache under `~/.cache/harbor/tasks/` on the first run and reuses it on later runs, which
needs the `harbor` package (`uv pip install -e '.[harbor]'`). Harbor Hub is asked with
`HARBOR_API_KEY` when that is set, and with your Harbor login otherwise. Any Harbor dataset
trains the same way, without a script of your own. For example, to train on SWE-bench
Verified:

```bash
python -m tinker_cookbook.recipes.harbor_rl.train dataset=swebench-verified@1.0
```

To train on a copy of a dataset that you can read and edit, download it into the current
directory and pass the folder:

```bash
harbor download terminal-bench/terminal-bench-2
python -m tinker_cookbook.recipes.harbor_rl.train dataset=./terminal-bench-2
```

## Task order and evaluation during training

Training takes the tasks in a random order fixed by `seed` (default `0`): the same `seed`
gives the same batches on every run, and another `seed` gives another order.

No tasks are evaluated during training unless you choose some, in one of two ways. Either
way, the model is evaluated on them every `eval_every` steps and at the end of training,
with one rollout per task.

`num_eval_tasks=N` holds `N` tasks of `dataset` out of training:

```bash
python -m tinker_cookbook.recipes.harbor_rl.train \
  harbor_hub=true \
  dataset=terminal-bench/terminal-bench-2 \
  model_name=Qwen/Qwen3.5-4B \
  groups_per_batch=8 group_size=4 \
  num_eval_tasks=10 eval_every=5
```

The same tasks are held out on every run, whatever the `seed`, so held-out reward
(`test/env/all/reward/total`) is comparable between runs.

`eval_dataset=<dataset>` evaluates on every task of a second dataset, named in the same
ways as `dataset`, and trains on all of `dataset`. For example, to train on the 100 terminal
tasks of `openthoughts/openthoughts-tblite` and evaluate on Terminal-Bench 2:

```bash
python -m tinker_cookbook.recipes.harbor_rl.train \
  harbor_hub=true \
  dataset=openthoughts/openthoughts-tblite \
  eval_dataset=terminal-bench/terminal-bench-2 \
  model_name=Qwen/Qwen3.5-4B \
  groups_per_batch=8 group_size=4 \
  eval_every=5
```

Setting both `eval_dataset` and `num_eval_tasks` raises a `ValueError`. Both work the same
with `harbor_server_url` and without a Harbor server. Eval rollouts run the same way as
training rollouts: as Harbor jobs with `harbor_server_url` or `harbor_hub`, and in sandboxes
created by the training loop without either.

For any other split, pass both lists to `cli_main()` from your own script:

```python
asyncio.run(cli_main(cli_config, train_tasks, eval_tasks=eval_tasks))
```

`HarborDatasetBuilder` and `HarborRelayDatasetBuilder` take the same `tasks`, `eval_tasks`
and `seed`.

## HarborTask
Harbor offers a standardized format for SWE/Terminal-Bench style task.
Adhering to this allows seperation between task creation layer and evaluation/training harness layer.
We can download the harbor datasets through `uvx harbor datasets download terminal-bench@2.0`.
By default, the task will land in `~/.cache/harbor/tasks/` with the structure
```
~/.cache/harbor/tasks/
  └── <shortuuid(task_id)>/       # deterministic hash for deduplication
      └── <task_name>/            # human-readable task directory
          ├── environment/
          │   └── Dockerfile
          ├── tests/
          │   └── test.sh
          ├── instruction.md
          ├── task.toml
          └── solution/
```
To use harbor tasks for training or evaluation, we designed the following interface

```python
@dataclass(frozen=True)
class HarborTask:
    task_name: str
    instruction: str
    task_dir: Path      # must contain environment/Dockerfile and tests/test.sh
    config: dict[str, Any] = field(default_factory=dict)
```

You can load the tasks of a dataset (e.g., 89 Terminal-Bench tasks) via `resolve_harbor_tasks()` in `harbor_env.py`, which takes the same names and folders as `dataset` on the training command:

```python
import asyncio

from tinker_cookbook.recipes.harbor_rl.harbor_env import resolve_harbor_tasks

tasks = asyncio.run(resolve_harbor_tasks("terminal-bench/terminal-bench-2"))
print(f"Loaded {len(tasks)} tasks")
print(tasks[0].task_name, tasks[0].task_dir)
```
`load_harbor_tasks()` does the same for a folder of tasks, without `asyncio`.
The training environment is implemented against this interface.
You can customize your own task as long as they conforms to the interface above.

## Sandbox Protocol and custom backends

### The Protocol

`tinker_cookbook.sandbox.sandbox_interface` defines `SandboxInterface`:

```python
@runtime_checkable
class SandboxInterface(Protocol):
    async def run_command(self, command: str, workdir: str | None = None, timeout: int = 60, max_output_bytes: int | None = None) -> SandboxResult: ...
    async def read_file(self, path: str, max_bytes: int | None = None, timeout: int = 60) -> SandboxResult: ...
    async def write_file(self, path: str, content: str | bytes, executable: bool = False, timeout: int = 60) -> SandboxResult: ...
    async def send_heartbeat(self) -> None: ...
    async def cleanup(self) -> None: ...
```

`ModalSandbox` and `SailSandbox` implement this interface.

### SandboxFactory and injection

`harbor_env.py` defines a backend-agnostic factory type and a default Modal implementation:

```python
SandboxFactory = Callable[[Path, int], Awaitable[SandboxInterface]]

async def default_sandbox_factory(env_dir: Path, timeout: int) -> SandboxInterface:
    """Create a Modal sandbox from a task environment directory."""
    import modal
    dockerfile_path = env_dir / "Dockerfile"
    image = modal.Image.from_dockerfile(path=str(dockerfile_path), context_dir=str(env_dir))
    return await ModalSandbox.create(image=image, timeout=timeout)
```

The first argument is the task's `environment/` directory (containing a Dockerfile and build context). Each backend converts this to its own image format internally (e.g. Modal builds a `modal.Image`).

`cli_main()` accepts an optional `sandbox_factory` parameter. When `None`, it uses the factory for `sandbox_backend`: `default_sandbox_factory` (Modal) by default, or `sail_sandbox_factory`. The factory flows through: `cli_main` -> `HarborDatasetBuilder` -> `HarborEnvGroupBuilder.make_envs()`.

The agent's commands run in the `workdir` the task declares under `[environment]` in `task.toml`, or in `/` if it declares none. Both built-in factories create a declared `workdir` that the image lacks, as Harbor does.

`sail_sandbox_factory` is the Sail equivalent. It boots the prebuilt image named in the task's `task.toml` when there is one, and otherwise builds the Dockerfile. A task that names a prebuilt image and has no Dockerfile gets the files in its `environment/` directory uploaded to its working directory, as Harbor does. From `task.toml` it also takes:

- `cpus`, `memory_mb`, and `storage_mb` (or the deprecated `memory` and `storage` strings Harbor still accepts), as the Sailbox's CPU count and its memory and disk limits. Sail rounds the memory and disk limits up to the sizes it supports, and gives every Sailbox at least 16 GiB of memory.
- `build_timeout_sec`, as the time allowed for the image pull or build (600 seconds when unset, as in Harbor).
- `network_mode` under `[environment]`, enforced as the Sailbox's egress policy: `no-network` (which the deprecated `allow_internet = false` also means) or `allowlist` with its `allowed_hosts`.

The factory runs each task in one Linux container with one network policy, and grades it in the same Sailbox. A Sailbox does not run the image's `ENTRYPOINT` or `CMD`, so no service starts. Before pulling or building the image, it rejects:

- `os = "windows"`, or a request for GPUs or a TPU.
- A `docker-compose.yaml` in `environment/`.
- A `healthcheck` or `[[steps]]`.
- A verifier in a separate environment (`environment_mode = "separate"` or a `[verifier.environment]` table).
- An `[agent]` or `[verifier]` network policy that differs from the environment's.

## Run without a Harbor server

The training loop creates Modal sandboxes directly. You can also supply a [custom sandbox factory](#sandboxfactory-and-injection).

```bash
uv pip install -e '.[modal,harbor]'
```

`harbor` is only needed to download a dataset by name; `.[modal]` is enough when `dataset`
is a folder of tasks. To run the sandboxes on [Sail](https://docs.sailresearch.com/sailbox-sdk)
instead, install the `sail` extra in place of `modal`, set `SAIL_API_KEY`, and add
`sandbox_backend=sail` to the command. Launch training:

```bash
python -m tinker_cookbook.recipes.harbor_rl.train \
    dataset=terminal-bench/terminal-bench-2 \
    model_name=moonshotai/Kimi-K2.6 \
    max_tokens=8192 \
    group_size=4 \
    groups_per_batch=8 \
    learning_rate=1e-5 \
    lora_rank=32 \
    wandb_project=cookbook_harbor_rl
```

## Evaluation

Evaluate a Tinker model or checkpoint on any Harbor dataset without training, with one
rollout per task. `dataset` takes the same [names and folders](#datasets) as on the training
command, and the same options choose where the rollouts run.

Through Harbor Hub, as in [Train through Harbor Hub](#train-through-harbor-hub):

```bash
export TINKER_API_KEY="<your-tinker-api-key>"
export HARBOR_API_KEY="<your-harbor-hub-api-key>"
python -m tinker_cookbook.recipes.harbor_rl.eval \
  harbor_hub=true \
  dataset=terminal-bench/terminal-bench-2 \
  model_name=Qwen/Qwen3.5-4B \
  checkpoint_url=tinker://YOUR_CHECKPOINT/sampler_weights/final
```

Leave out `checkpoint_url` to evaluate the base model. `harbor_organization` and `harbor_agent`
work as in training. So do `harbor_server_url=http://127.0.0.1:8390` in place of
`harbor_hub=true`, for [your own Harbor server](#train-through-your-own-harbor-server), and
`harbor_environment` with it; name the dataset as that section does, for example
`dataset=terminal-bench@2.0`. Harbor then runs the sandboxes, the agent's tools and the grader,
so setting `sandbox_backend`, `sandbox_timeout`, `command_timeout`, `grader_timeout` or a custom
`sandbox_factory` raises a `ValueError`.

Without Harbor, the evaluation creates Modal sandboxes itself, or Sailboxes with
`sandbox_backend=sail`, as in [Run without a Harbor server](#run-without-a-harbor-server):

```bash
python -m tinker_cookbook.recipes.harbor_rl.eval \
    dataset=terminal-bench/terminal-bench-2 \
    checkpoint_url=tinker://YOUR_CHECKPOINT/sampler_weights/final \
    max_turns=200 \
    max_tokens=8192 \
    temperature=1.0
```

Either way the command prints the pass rate and writes `config.json`, a line per task
(`asummary.txt`), the errors (`aerr.txt`) and each task's last turn (`<task>.txt`) to
`<output_path>/<timestamp>/` (default: `tinker_cookbook/recipes/harbor_rl/scripts/results/<timestamp>/`).
`max_tasks=N` evaluates a random `N` of the tasks.

From your own code, call `run_eval(config, tasks)` with an `EvalConfig`. It also accepts a
`sandbox_factory` for custom sandbox backends.

`scripts/eval_harbor_rl.py` runs Terminal-Bench and SWE-bench Verified without Harbor in one
command (`benchmarks=terminal_bench,swe_bench`). It reads both from folders under
`~/.cache/harbor/tasks/`:

```bash
uvx harbor datasets download terminal-bench@2.0 -o ~/.cache/harbor/tasks/terminal-bench-2.0
uvx harbor datasets download swebench-verified@1.0 -o ~/.cache/harbor/tasks/swebench-verified-1.0
```

We evaluated SWE-Bench-Verified-1.0 and Terminal-Bench-2.0 at 32K context length and naive agent harness with no advanced features like context compatification that summarizes the tool calling history.

### Results: Kimi-K2.6 (32K context, no compaction)

| Benchmark | Total | PASS | FAIL | ERROR | Pass Rate |
|-----------|-------|------|------|-------|-----------|
| SWE-Bench Verified 1.0 | 500 | 145 (29.0%) | 52 (10.4%) | 303 (60.6%) | 29.0% |
| Terminal-Bench 2.0 | 89 | 14 (15.7%) | 31 (34.8%) | 44 (49.4%) | 15.7% |

**Config**: `max_turns=200, max_tokens=8192, temperature=1.0, sandbox_timeout=3600s`

All ERRORs are context window overflow (`prompt_tokens + max_tokens > 32768`).
These occur when the conversation history exceeds ~24.5K tokens, leaving insufficient room for the 8192 `max_tokens` generation budget.
