"""Downstream compatibility tests for tinker_cookbook.messages.

Validates that the message types and content helpers downstream projects import stay
stable.
"""

from tinker_cookbook import messages
from tinker_cookbook.messages import (
    Message,
    ToolCall,
    TrainOnWhat,
    ensure_text,
    format_content_as_string,
    get_text_content,
)

# ---------------------------------------------------------------------------
# Type exports
# ---------------------------------------------------------------------------


PUBLIC_NAMES = [
    "AudioPart",
    "Content",
    "ContentPart",
    "ImagePart",
    "Message",
    "Role",
    "TextPart",
    "ThinkingPart",
    "ToolCall",
    "ToolSpec",
    "TrainOnWhat",
    "UnparsedToolCall",
    "ensure_list",
    "ensure_text",
    "format_content_as_string",
    "get_text_content",
    "message_to_jsonable",
]


def test_public_names_are_importable():
    missing = [name for name in PUBLIC_NAMES if not hasattr(messages, name)]
    assert not missing


class TestTypeExports:
    """Verify that all types used by downstream are importable."""

    def test_tool_call_constructable(self):
        tc = ToolCall(
            function=ToolCall.FunctionBody(
                name="my_tool",
                arguments='{"key": "value"}',
            ),
            id="call_123",
        )
        assert tc.function.name == "my_tool"
        assert tc.id == "call_123"

    def test_train_on_what_has_expected_values(self):
        # Downstream uses at least LAST_ASSISTANT_MESSAGE
        assert hasattr(TrainOnWhat, "LAST_ASSISTANT_MESSAGE")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


class TestUtilityFunctions:
    def test_ensure_text_with_string(self):
        assert ensure_text("hello") == "hello"

    def test_get_text_content(self):
        msg: Message = {"role": "user", "content": "hello"}
        assert get_text_content(msg) == "hello"


# ---------------------------------------------------------------------------
# Signature checks
# ---------------------------------------------------------------------------


class TestSignatures:
    """Verify that key function signatures haven't changed."""

    def test_ensure_text_signature(self):
        from tests.downstream_compat.sig_helpers import assert_params

        assert_params(ensure_text, ["content"])

    def test_format_content_as_string_signature(self):
        from tests.downstream_compat.sig_helpers import assert_params

        assert_params(format_content_as_string, ["content", "separator"])

    def test_get_text_content_signature(self):
        from tests.downstream_compat.sig_helpers import assert_params

        assert_params(get_text_content, ["message"])
