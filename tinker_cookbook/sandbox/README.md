# Sandboxing

This directory contains code execution backends for sandboxed evaluation (e.g., grading code in RL environments).

There are currently three available backends: SandboxFusion for local execution, and Modal or boxd for cloud execution.

## Backends

### SandboxFusion (local Docker)

[Sandbox Fusion](https://bytedance.github.io/SandboxFusion/) is a Docker-based code execution sandbox. Start a local sandbox in Docker with:

```bash
docker run -it -p 8080:8080 volcengine/sandbox-fusion:server-20250609
```

For RL workloads, you may want higher concurrency. See [`recipes/code_rl/sandbox_config/local.yaml`](../recipes/code_rl/sandbox_config/local.yaml) for an example configuration that can be mounted with `-v`, and see [`recipes/code_rl/README.md`](../recipes/code_rl/README.md) for instructions on using it.

If you prefer not to use Docker, see the [Sandbox Fusion repository](https://github.com/bytedance/SandboxFusion?tab=readme-ov-file#installation) for manual setup.

Example usage:

```python
from tinker_cookbook.sandbox import SandboxFusionClient

client = SandboxFusionClient()
success, response = await client.run(
    code="print('hello')",
    files={"data.txt": "some content"},
    timeout=30,
)
await client.close()
```

Environment variables:

- `SANDBOX_URL`: Endpoint URL (default: `http://localhost:8080/run_code`)
- `SANDBOX_MAX_CONCURRENCY`: Max concurrent requests (default: 4)

### Modal (cloud)

[Modal Sandboxes](https://modal.com/products/sandboxes) provide cloud-based isolated execution environments. Requires authentication with: `modal token new`

Example usage:

```python
from tinker_cookbook.sandbox.modal_sandbox import ModalSandbox, ModalSandboxPool

# Single sandbox (conforms to SandboxInterface)
sandbox = await ModalSandbox.create()
await sandbox.write_file("/workspace/code.py", "print('hello')")
result = await sandbox.run_command("python /workspace/code.py", workdir="/workspace")
print(result.stdout)
await sandbox.cleanup()

# Pool for concurrent execution (recommended for RL workloads)
pool = ModalSandboxPool(pool_size=32)
result = await pool.run_in_workdir(
    files={"code.py": "print('hello')"},
    command=["python", "code.py"],
)
print(result.stdout)
```

Environment variables:

- `MODAL_POOL_SIZE`: Number of sandboxes in the pool (default: 32)

### boxd (cloud)

[boxd](https://boxd.sh?ref=tinker-cookbook) runs each sandbox as a cloud VM (Ubuntu 24.04 with Python 3). Commands run as root in a fresh `bash -lc`, like in a container. Each machine is isolated: it is on no private network with your other machines and has no boxd credentials inside. It does have outbound internet access.

Install the extra and set your API key (create one with `boxd auth keys create <name>`, see the [boxd docs](https://docs.boxd.sh/cli/authentication?ref=tinker-cookbook)):

```bash
uv pip install 'tinker-cookbook[boxd] @ git+https://github.com/thinking-machines-lab/tinker-cookbook.git@nightly'
export BOXD_API_KEY=...
```

Example usage:

```python
from tinker_cookbook.sandbox.boxd_sandbox import BoxdSandbox, BoxdSandboxPool

# Single sandbox (conforms to SandboxInterface)
sandbox = await BoxdSandbox.create(timeout=600)
await sandbox.write_file("/workspace/code.py", "print('hello')")
result = await sandbox.run_command("python3 /workspace/code.py", workdir="/workspace")
print(result.stdout)
await sandbox.cleanup()

# Pool for concurrent execution (recommended for RL workloads)
pool = BoxdSandboxPool(pool_size=32)
result = await pool.run_in_workdir(
    files={"code.py": "print('hello')"},
    command=["python3", "code.py"],
)
print(result.stdout)
await pool.terminate()
```

`cleanup()` deletes the machine. `timeout` is the machine's lifetime in seconds: boxd deletes it after that time even if `cleanup()` never runs, for example when a training job crashes. The pool uses each machine for one request and then deletes it, so nothing carries over between requests. If machines can't be created (a refused API key, a missing snapshot, or 10 failures in a row), `run_in_workdir` raises `SandboxError`. Machines are labelled `created-by=tinker-cookbook`.

`BoxdSandbox.create` takes `vcpu` and `memory` (default 1 vCPU and 4 GB), `from_snapshot` to start from a [snapshot](https://docs.boxd.sh/guides/snapshots?ref=tinker-cookbook) you prepared (the machine keeps the snapshot's size), and `setup_command` to install packages before the sandbox is returned. For the MBPP and LiveCodeBench benchmarks in `eval/`, pass it as the factory: `BenchmarkConfig(sandbox_factory=functools.partial(BoxdSandbox.create, timeout=1800))`. Each example gets its own machine, so keep `concurrency` within your org's machine limit.

Environment variables:

- `BOXD_API_KEY`: API key (required)
- `BOXD_ORG`: Org to create machines in (default: the org of the API key)
- `BOXD_REGION`: Region to create machines in, e.g. `fra` or `nyc`
- `BOXD_POOL_SIZE`: Number of sandboxes in the pool (default: 32)
- `BOXD_CREATION_RATE_LIMIT`: Max sandbox creations the pool starts per second (default: 4)
