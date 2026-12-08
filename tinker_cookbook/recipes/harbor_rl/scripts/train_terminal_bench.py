"""
Load Terminal-Bench tasks from the Harbor cache and launch RL training.
"""

import asyncio

import chz

from tinker_cookbook.recipes.harbor_rl.harbor_env import hold_out_eval_tasks, load_harbor_tasks
from tinker_cookbook.recipes.harbor_rl.train import CLIConfig, cli_main

TERMINAL_BENCH_DATASET = "terminal-bench-2.0/terminal-bench"


@chz.chz
class TerminalBenchCLIConfig(CLIConfig):
    """Command-line configuration for Harbor RL training on Terminal-Bench."""

    # Tasks held out of training and evaluated every eval_every steps.
    num_eval_tasks: int = 0


if __name__ == "__main__":
    cli_config = chz.entrypoint(TerminalBenchCLIConfig)
    train_tasks, eval_tasks = hold_out_eval_tasks(
        load_harbor_tasks(TERMINAL_BENCH_DATASET), cli_config.num_eval_tasks
    )
    asyncio.run(cli_main(cli_config, train_tasks, eval_tasks=eval_tasks))
