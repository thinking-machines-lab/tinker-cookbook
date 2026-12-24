import asyncio
import sys

import chz
from tml_renderers import renderers
from tml_renderers.renderer import Renderer

from tinker_cookbook import cli_utils
from tinker_cookbook.messages import TrainOnWhat
from tinker_cookbook.model_info import get_default_renderer
from tinker_cookbook.recipes.chat_sl import chat_datasets
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.utils.session_naming import default_cookbook_session_name

DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini-Base"


def _renderer(model_name: str) -> Renderer:
    if model_name.split(":", 1)[0] == DEFAULT_MODEL_NAME:
        # Teach Mini-Base the Inkling chat format, not its default Inkling2RoleColon format.
        return renderers.Inkling2()
    return get_default_renderer(model_name)


def build_config_blueprint(model_name: str = DEFAULT_MODEL_NAME) -> chz.Blueprint[train.Config]:
    common_config = ChatDatasetBuilderCommonConfig(
        renderer=_renderer(model_name),
        max_length=32768,
        batch_size=128,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset = chat_datasets.NoRobotsBuilder(common_config=common_config)
    if 0:  # To swap in your own dataset:
        dataset = FromConversationFileBuilder(
            common_config=common_config, file_path="/path/to/your/dataset.jsonl"
        )
        # ^^^ Create a dataset from a JSONL file in the same format as
        # tinker_cookbook/example_data/conversations.jsonl
    return chz.Blueprint(train.Config).apply(
        {
            "log_path": cli_utils.runs_path("sl_basic"),
            "model_name": model_name,
            "recipe_name": "recipe_sl_basic",
            "dataset_builder": dataset,
            "learning_rate": 2e-4,
            "lr_schedule": "linear",
            "num_epochs": 1,
            "eval_every": 8,
        }
    )


def main(config: train.Config):
    if config.session_name is None:
        config = chz.replace(
            config,
            session_name=default_cookbook_session_name("sl-basic", wandb_name=config.wandb_name),
        )
    # Avoid clobbering log dir from your previous run:
    cli_utils.check_log_dir(config.log_path, behavior_if_exists="ask")
    asyncio.run(train.main(config))


if __name__ == "__main__":
    # Resolve model_name first so the renderer and dataset tokenizer follow it.
    model_name = cli_utils.model_name_from_argv(sys.argv[1:], default=DEFAULT_MODEL_NAME)
    blueprint = build_config_blueprint(model_name)
    blueprint.make_from_argv(sys.argv[1:])
    main(blueprint.make())
