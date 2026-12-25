import json
from typing import cast

import pytest
from tml_renderers import renderers

from tinker_cookbook.messages import Message, TrainOnWhat
from tinker_cookbook.supervised.data import FromConversationFileBuilder, build_supervised_examples
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

USER: Message = {"role": "user", "content": "What is 2+2?"}


def test_last_assistant_message_trains_only_the_last_turn():
    renderer = renderers.Qwen35()
    convo: list[Message] = [
        USER,
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "And 3+3?"},
        {"role": "assistant", "content": "6"},
    ]

    [(model_input, weights)] = build_supervised_examples(
        convo, renderer, TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    trained = [t for t, w in zip(model_input.to_ints(), weights.tolist()) if w > 0]

    assert renderer.tokenizer.decode(trained).endswith("6<|im_end|>")
    assert "4" not in renderer.tokenizer.decode(trained)


def test_customized_rejects_a_trainable_user_message():
    convo: list[Message] = [
        {**USER, "trainable": True},
        {"role": "assistant", "content": "4"},
    ]

    with pytest.raises(ValueError, match="message 0 has role 'user'"):
        build_supervised_examples(convo, renderers.Qwen35(), TrainOnWhat.CUSTOMIZED)


def test_customized_rejects_an_assistant_message_without_trainable():
    convo: list[Message] = [USER, {"role": "assistant", "content": "4"}]

    with pytest.raises(ValueError, match="message 1 is an assistant message without trainable"):
        build_supervised_examples(convo, renderers.Qwen35(), TrainOnWhat.CUSTOMIZED)


def test_builder_rejects_a_mode_that_only_the_old_renderers_support(tmp_path):
    path = tmp_path / "conversations.jsonl"
    path.write_text(json.dumps({"messages": [USER, {"role": "assistant", "content": "4"}]}) + "\n")
    builder = FromConversationFileBuilder(
        file_path=str(path),
        common_config=ChatDatasetBuilderCommonConfig(
            renderer=renderers.Qwen35(),
            max_length=None,
            batch_size=1,
            # The value of the deprecated TrainOnWhat.ALL_TOKENS.
            train_on_what=cast(TrainOnWhat, "all_tokens"),
        ),
    )
    train, _ = builder()

    with pytest.raises(ValueError, match="Use LAST_ASSISTANT_MESSAGE, LAST_ASSISTANT_TURN"):
        train.get_batch(0)
