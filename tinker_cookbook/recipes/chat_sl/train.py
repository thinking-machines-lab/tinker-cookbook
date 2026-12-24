"""
Basic CLI for training with supervised learning. Currently only used for integration tests.

"""

import asyncio
from datetime import datetime

import chz
from tml_renderers import renderers
from tml_renderers.renderer import Renderer

from tinker_cookbook import checkpoint_utils, cli_utils
from tinker_cookbook.eval.evaluators import EvaluatorBuilder
from tinker_cookbook.messages import TrainOnWhat
from tinker_cookbook.recipes.chat_sl import chat_datasets
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilder, ChatDatasetBuilderCommonConfig
from tinker_cookbook.utils.lr_scheduling import LRSchedule

DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini-Base"


@chz.chz
class CLIConfig:
    # Required parameters
    log_path: str | None = None
    model_name: str = DEFAULT_MODEL_NAME
    load_checkpoint_path: str | None = None
    dataset: str = "no_robots"

    # Training parameters
    learning_rate: float = 1e-4
    lr_schedule: LRSchedule = "linear"
    num_epochs: int = 1

    # Model parameters
    lora_rank: int = 32

    # Infrastructure parameters
    base_url: str | None = None

    # Checkpointing and evaluation
    save_every: int = 20
    eval_every: int = 20
    infrequent_eval_every: int = 100
    inline_evals: str | None = None

    # Dataset-specific parameters
    renderer: Renderer | None = None
    train_on_what: TrainOnWhat | None = None
    max_length: int | None = 16384
    batch_size: int = 256

    # Logging parameters
    wandb_project: str | None = None
    wandb_name: str | None = None
    # Display name for the Tinker session; defaults to wandb_name, or the
    # generated run name when wandb_name is unset.
    session_name: str | None = None

    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"

    max_steps: int | None = None

    # Rolling checkpoint cadence (0 = disabled).
    rolling_save_every: int = 0
    rolling_ttl_seconds: int = 7200


def get_dataset_builder(
    dataset: str,
    model_name: str,
    renderer: Renderer,
    max_length: int | None,
    batch_size: int,
    train_on_what: TrainOnWhat | None = None,
) -> ChatDatasetBuilder:
    # Note that sft/train can work with non-chat datasets, but this CLI only supports chat datasets
    common_config = ChatDatasetBuilderCommonConfig(
        renderer=renderer,
        max_length=max_length,
        batch_size=batch_size,
        train_on_what=train_on_what,
    )

    if dataset == "tulu3":
        return chat_datasets.Tulu3Builder(common_config=common_config)
    elif dataset == "no_robots":
        return chat_datasets.NoRobotsBuilder(common_config=common_config)
    elif dataset == "lean_workbook_tactics":
        return chat_datasets.LeanWorkbookTacticsBuilder(common_config=common_config)
    elif dataset.endswith(".jsonl"):
        # Load conversations from a JSONL file
        return FromConversationFileBuilder(
            common_config=common_config,
            file_path=dataset,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def get_infrequent_evaluator_builders(
    inline_evals: str | None, renderer: Renderer, model_name: str
) -> list[EvaluatorBuilder]:
    if inline_evals is None:
        return []
    elif inline_evals == "inspect":
        from tinker_cookbook.eval.inspect_evaluators import InspectEvaluatorBuilder

        builder = InspectEvaluatorBuilder(
            tasks=["inspect_evals/gsm8k", "inspect_evals/ifeval"],
            renderer=renderer,
            model_name=model_name,
            temperature=0.6,
            max_tokens=1000,
            limit=None,
            debug_errors=True,
            log_dir=None,
            max_connections=512,
            log_level="INFO",
        )
        return [builder]
    else:
        raise ValueError(f"Unknown inline evaluator: {inline_evals}")


def _renderer(
    model_name: str,
    renderer: Renderer | None,
    load_checkpoint_path: str | None,
    base_url: str | None,
) -> Renderer:
    if renderer is not None:
        return renderer
    if model_name.split(":", 1)[0] == DEFAULT_MODEL_NAME:
        # Teach Mini-Base the Inkling chat format, not its default Inkling2RoleColon format.
        return renderers.Inkling2()
    return checkpoint_utils.resolve_renderer(
        model_name=model_name,
        renderer=None,
        load_checkpoint_path=load_checkpoint_path,
        base_url=base_url,
    )


def cli_main(cli_config: CLIConfig):
    # build full config
    model_name = cli_config.model_name.replace("/", "-")
    date_and_time = datetime.now().strftime("%Y-%m-%d-%H-%M")
    run_name = f"{cli_config.dataset}-{model_name}-{cli_config.lora_rank}rank-{cli_config.learning_rate}lr-{cli_config.batch_size}batch-{date_and_time}"
    if cli_config.log_path is not None:
        log_path = cli_config.log_path
    else:
        log_path = cli_utils.runs_path("chat_sl", run_name)

    if cli_config.wandb_name is not None:
        wandb_name = cli_config.wandb_name
    else:
        wandb_name = run_name

    cli_utils.check_log_dir(log_path, behavior_if_exists=cli_config.behavior_if_log_dir_exists)
    renderer = _renderer(
        cli_config.model_name,
        cli_config.renderer,
        cli_config.load_checkpoint_path,
        cli_config.base_url,
    )
    config = train.Config(
        log_path=log_path,
        model_name=cli_config.model_name,
        recipe_name="recipe_chat_sl",
        load_checkpoint_path=cli_config.load_checkpoint_path,
        dataset_builder=get_dataset_builder(
            cli_config.dataset,
            cli_config.model_name,
            renderer,
            cli_config.max_length,
            cli_config.batch_size,
            cli_config.train_on_what,
        ),
        evaluator_builders=[],
        infrequent_evaluator_builders=get_infrequent_evaluator_builders(
            cli_config.inline_evals,
            renderer,
            cli_config.model_name,
        ),
        learning_rate=cli_config.learning_rate,
        lr_schedule=cli_config.lr_schedule,
        num_epochs=cli_config.num_epochs,
        base_url=cli_config.base_url,
        wandb_project=cli_config.wandb_project,
        wandb_name=wandb_name,
        session_name=cli_config.session_name or wandb_name,
        lora_rank=cli_config.lora_rank,
        save_every=cli_config.save_every,
        eval_every=cli_config.eval_every,
        infrequent_eval_every=cli_config.infrequent_eval_every,
        max_steps=cli_config.max_steps,
        rolling_save_every=cli_config.rolling_save_every,
        rolling_ttl_seconds=cli_config.rolling_ttl_seconds,
    )
    asyncio.run(train.main(config))


if __name__ == "__main__":
    cli_config = chz.entrypoint(CLIConfig)
    cli_main(cli_config)
