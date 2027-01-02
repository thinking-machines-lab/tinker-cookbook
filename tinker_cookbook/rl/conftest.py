import pytest

from tinker_cookbook.rl import message_env
from tinker_cookbook.testing_utils import patch_fake_parsing


@pytest.fixture
def fake_renderer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ``message_env`` so a fake with ``build_generation_prompt`` drives
    ``EnvFromMessageEnv``. The fake is also its own parser.
    """
    monkeypatch.setattr(
        message_env,
        "_render_prompt",
        lambda renderer, messages: (renderer.build_generation_prompt(messages), renderer),
    )
    monkeypatch.setattr(
        message_env,
        "_bridge_prompt",
        lambda renderer, observation, action, history, next_messages: (
            renderer.build_generation_prompt([*history, *next_messages]),
            renderer,
        ),
    )
    patch_fake_parsing(monkeypatch, message_env)
