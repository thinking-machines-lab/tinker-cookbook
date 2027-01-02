import asyncio
from datetime import datetime

import chz
from tml_renderers import renderers
from tml_renderers.renderer import Renderer

from tinker_cookbook import cli_utils
from tinker_cookbook.model_info import get_default_renderer
from tinker_cookbook.recipes.multiplayer_rl.twenty_questions.env import (
    TwentyQuestionsDatasetBuilder,
)
from tinker_cookbook.rl import train


@chz.chz
class CLIConfig:
    model_name: str = "Qwen/Qwen3.5-4B"
    renderer: Renderer | None = renderers.Qwen35.disable_thinking()
    group_size: int = 8
    num_epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 3e-5
    max_tokens: int = 20
    eval_every: int = 5
    save_every: int = 20
    wandb_project: str | None = None
    wandb_name: str | None = None
    # Display name for the Tinker session; defaults to wandb_name, or the
    # generated run name when wandb_name is unset.
    session_name: str | None = None
    log_path: str | None = None

    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"

    max_steps: int | None = None


def build_config(cli_config: CLIConfig) -> train.Config:
    model_name = cli_config.model_name
    renderer = cli_config.renderer or get_default_renderer(cli_config.model_name)

    date_and_time = datetime.now().strftime("%Y-%m-%d-%H-%M")
    run_name = f"{model_name}-{cli_config.group_size}group-{cli_config.batch_size}batch-{cli_config.learning_rate}lr-{date_and_time}"
    if cli_config.log_path is not None:
        log_path = cli_config.log_path
    else:
        log_path = cli_utils.runs_path("twenty-questions-rl", run_name)
    if cli_config.wandb_name is not None:
        wandb_name = cli_config.wandb_name
    else:
        wandb_name = run_name

    dataset_builder = TwentyQuestionsDatasetBuilder(
        batch_size=cli_config.batch_size,
        renderer=renderer,
        group_size=cli_config.group_size,
        num_epochs=cli_config.num_epochs,
    )

    return train.Config(
        model_name=model_name,
        recipe_name="recipe_multiplayer_twenty_questions",
        log_path=log_path,
        dataset_builder=dataset_builder,
        learning_rate=cli_config.learning_rate,
        max_tokens=cli_config.max_tokens,
        eval_every=cli_config.eval_every,
        save_every=cli_config.save_every,
        wandb_project=cli_config.wandb_project,
        wandb_name=wandb_name,
        session_name=cli_config.session_name or wandb_name,
        max_steps=cli_config.max_steps,
    )


if __name__ == "__main__":
    cli_config = chz.entrypoint(CLIConfig)
    config = build_config(cli_config)
    # Avoid clobbering log dir from your previous run:
    cli_utils.check_log_dir(
        config.log_path, behavior_if_exists=cli_config.behavior_if_log_dir_exists
    )
    asyncio.run(train.main(config))
