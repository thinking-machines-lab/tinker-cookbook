import asyncio
from pathlib import Path

import chz
from tml_renderers.renderer import Renderer

from tinker_cookbook import cli_utils
from tinker_cookbook.recipes.harbor_rl.eval import (
    EvalConfig,
    TaskResult,
    print_summary,
    run_eval,
)
from tinker_cookbook.recipes.harbor_rl.harbor_env import (
    load_harbor_tasks,
)
from tinker_cookbook.sandbox import CloudSandboxBackend

DATASETS: dict[str, str] = {
    "terminal_bench": "terminal-bench-2.0/terminal-bench",
    "swe_bench": "swebench-verified-1.0/swebench-verified",
}


@chz.chz
class CLIConfig:
    model_name: str = "moonshotai/Kimi-K2.6"
    checkpoint_url: str | None = None
    benchmarks: str = "terminal_bench"
    output_path: str = cli_utils.runs_path("harbor_eval")

    max_turns: int = 200
    max_tokens: int = 8192
    temperature: float = 0.1
    sandbox_timeout: int = 3600
    command_timeout: int = 120
    grader_timeout: int = 60
    sandbox_backend: CloudSandboxBackend = "modal"
    max_tasks: int | None = None

    base_url: str | None = None
    renderer: Renderer | None = None


def parse_benchmarks(benchmarks: str) -> list[str]:
    names = [name.strip() for name in benchmarks.split(",") if name.strip()]
    unknown = sorted(set(names) - set(DATASETS))
    if unknown:
        raise ValueError(f"Unknown Harbor benchmark(s): {unknown}. Available: {sorted(DATASETS)}")
    if not names:
        raise ValueError("At least one benchmark must be specified")
    return names


async def run_benchmark(cli_config: CLIConfig, benchmark: str) -> list[TaskResult]:
    eval_config = EvalConfig(
        model_name=cli_config.model_name,
        output_path=str(Path(cli_config.output_path) / benchmark),
        max_turns=cli_config.max_turns,
        max_tokens=cli_config.max_tokens,
        temperature=cli_config.temperature,
        sandbox_timeout=cli_config.sandbox_timeout,
        command_timeout=cli_config.command_timeout,
        grader_timeout=cli_config.grader_timeout,
        sandbox_backend=cli_config.sandbox_backend,
        max_tasks=cli_config.max_tasks,
        checkpoint_url=cli_config.checkpoint_url,
        base_url=cli_config.base_url,
        renderer=cli_config.renderer,
    )
    tasks = load_harbor_tasks(DATASETS[benchmark])
    print(f"Running {benchmark} on {len(tasks)} tasks")
    results = await run_eval(eval_config, tasks)
    print_summary(benchmark, results)
    return results


async def main(cli_config: CLIConfig) -> None:
    for benchmark in parse_benchmarks(cli_config.benchmarks):
        _ = await run_benchmark(cli_config, benchmark)


if __name__ == "__main__":
    config = chz.entrypoint(CLIConfig)
    asyncio.run(main(config))
