import asyncio
import sys

import chz

from tinker_cookbook import cli_utils, model_info
from tinker_cookbook.recipes.math_rl.math_env import Gsm8kDatasetBuilder
from tinker_cookbook.rl import train
from tinker_cookbook.utils.session_naming import default_cookbook_session_name

DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini-Base"


def build_config_blueprint(model_name: str = DEFAULT_MODEL_NAME) -> chz.Blueprint[train.Config]:
    renderer_name = model_info.get_recommended_renderer_name(model_name)
    builder = Gsm8kDatasetBuilder(
        batch_size=128,
        group_size=16,
        renderer_name=renderer_name,
        model_name_for_tokenizer=model_name,
    )

    return chz.Blueprint(train.Config).apply(
        {
            "model_name": model_name,
            "recipe_name": "recipe_rl_basic",
            "renderer_name": renderer_name,
            "log_path": cli_utils.runs_path("rl_basic"),
            "dataset_builder": builder,
            "learning_rate": 4e-5,
            "max_tokens": 256,
            "eval_every": 0,
        }
    )


def main(config: train.Config):
    if config.session_name is None:
        config = chz.replace(
            config,
            session_name=default_cookbook_session_name("rl-basic", wandb_name=config.wandb_name),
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
