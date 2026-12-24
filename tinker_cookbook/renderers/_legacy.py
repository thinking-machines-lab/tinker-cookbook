"""Names that only the deprecated renderer API uses."""

import importlib.util
import os
import sys
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, TypeAlias, runtime_checkable

from tinker_cookbook import tokenizer_utils
from tinker_cookbook.messages import Message
from tinker_cookbook.tokenizer_utils import TmlTokenizer, Tokenizer


def ensure_tml_renderers_importable() -> None:
    """Make ``tml_renderers`` importable, falling back to ``TML_RENDERERS_SOURCE_DIR``."""
    if importlib.util.find_spec("tml_renderers") is not None:
        return

    if env_path := os.environ.get("TML_RENDERERS_SOURCE_DIR"):
        source_dir = Path(env_path).expanduser()
        if (source_dir / "tml_renderers").exists():
            source_str = str(source_dir)
            inserted = False
            if source_str not in sys.path:
                sys.path.insert(0, source_str)
                inserted = True
            if importlib.util.find_spec("tml_renderers") is not None:
                return
            if inserted:
                sys.path.remove(source_str)

    raise ModuleNotFoundError(
        "Could not import dependency 'tml_renderers'. Reinstall tinker-cookbook, "
        "or set TML_RENDERERS_SOURCE_DIR to a directory containing the tml_renderers package."
    )


@runtime_checkable
class SupportsTmlTokenizer(Protocol):
    """Tokenizer facade that exposes an underlying :class:`TmlTokenizer`."""

    tml_tokenizer: TmlTokenizer


TmlTokenizerFamily: TypeAlias = Literal["o200k_base_chat", "h200k_base_chat", "kimi_k3", "qwen4"]


def get_tokenizer(model_name: str) -> Tokenizer:
    """``tokenizer_utils.get_tokenizer``, with the ungated mirror for the retired Llama 3 models."""
    if model_name.startswith("meta-llama/Llama-3"):
        model_name = "thinkingmachineslabinc/meta-llama-3-instruct-tokenizer"
    return tokenizer_utils.get_tokenizer(model_name)


class ParseTermination(StrEnum):
    """How a sampled response ended, as observed by ``Renderer.parse_response``.

    Each consumer chooses its own policy from this signal:

    - Eval grading (``EnvFromMessageEnv``): grade anything that terminated cleanly,
      i.e. ``termination.is_clean`` (``STOP_SEQUENCE`` or ``EOS``).
    - Strict format rewards (``ProblemEnv`` with ``require_stop_sequence_for_format=True``):
      only reward ``termination.is_stop_sequence`` (``STOP_SEQUENCE`` exclusively).
    - Lenient format rewards: ``termination.is_clean``.

    Replacing the previous ``parse_success: bool`` lets each call site express its
    policy explicitly instead of leaning on a bool whose meaning silently shifted
    between consumers (see issue #685 / #339).
    """

    STOP_SEQUENCE = "stop_sequence"
    """The renderer's expected stop signal (``\\n\\nUser:``, ``<|im_end|>``, ...) fired."""

    EOS = "eos"
    """Termination via the model's EOS token, accepted as a fallback by some renderers."""

    MALFORMED = "malformed"
    """Response did not terminate cleanly (truncated, multiple stop signals, ...)."""

    @property
    def is_clean(self) -> bool:
        """True for any clean termination — what eval grading should gate on."""
        return self != ParseTermination.MALFORMED

    @property
    def is_stop_sequence(self) -> bool:
        """True only for the renderer's expected stop signal — strict format-reward gate."""
        return self == ParseTermination.STOP_SEQUENCE


class TrainOnWhat(StrEnum):
    """Enum controlling which parts of the sequence to compute loss on.

    Members:
        LAST_ASSISTANT_MESSAGE: Train only on the final assistant message.
        LAST_ASSISTANT_TURN: Train on the last assistant turn (including any
            tool calls and tool responses leading to the final assistant reply).
        ALL_ASSISTANT_MESSAGES: Train on every assistant message in the conversation.
        ALL_MESSAGES: Train on all messages regardless of role.
        ALL_TOKENS: Train on every token in the sequence (including special tokens).
        ALL_USER_AND_SYSTEM_MESSAGES: Train on user and system messages only.
        CUSTOMIZED: Use per-message ``train`` flags from the dataset.
    """

    LAST_ASSISTANT_MESSAGE = "last_assistant_message"
    LAST_ASSISTANT_TURN = "last_assistant_turn"
    ALL_ASSISTANT_MESSAGES = "all_assistant_messages"
    ALL_MESSAGES = "all_messages"
    ALL_TOKENS = "all_tokens"
    ALL_USER_AND_SYSTEM_MESSAGES = "all_user_and_system_messages"
    CUSTOMIZED = "customized"


class ParseFailureKind(StrEnum):
    """What kind of parse failure a sampled response exhibits.

    The renderer layer produces two orthogonal failure signals:

    - :class:`ParseTermination` (``MALFORMED``) reports *structural* failures:
      the response framing itself is broken (no stop signal, truncated stream,
      duplicated stop tokens).  The conversation state can no longer be
      re-rendered faithfully, so callers should treat the episode as
      unrecoverable.
    - ``message["unparsed_tool_calls"]`` reports *content* failures: the
      framing terminated cleanly but a tool block inside it could not be
      parsed (invalid JSON, missing fields, an unterminated tool block).
      The conversation remains coherent, so callers may retry (e.g. inject a
      corrective message and sample again).

    :func:`classify_parse_failure` folds both signals into this enum.
    """

    STRUCTURAL = "structural"
    """Broken framing: the response did not terminate cleanly.  Not
    recoverable within the episode — the stream state is corrupted."""

    CONTENT = "content"
    """Clean framing with unparsable content (tool-call JSON errors,
    unterminated tool blocks).  Recoverable: the conversation is still
    coherent and the model can be asked to try again."""


PARSE_FAILURE_DETAIL_MAX_CHARS = 16384
"""Cap on the human-readable detail string returned by
:func:`classify_parse_failure` (raw model output can be arbitrarily long)."""


def classify_parse_failure(
    message: Message, termination: ParseTermination
) -> tuple[ParseFailureKind, str] | None:
    """Classify the parse failure (if any) in a ``parse_response`` result.

    This is the typed accessor over the two failure channels that
    ``Renderer.parse_response`` already produces: the
    :class:`ParseTermination` (structural signal) and
    ``message["unparsed_tool_calls"]`` (content signal).

    Args:
        message (Message): The message returned by ``parse_response``.
        termination (ParseTermination): The termination returned alongside it.

    Returns:
        tuple[ParseFailureKind, str] | None: ``None`` when the response parsed
            cleanly with no tool-call errors.  Otherwise a ``(kind, detail)``
            pair where ``detail`` is a human-readable description (truncated
            to :data:`PARSE_FAILURE_DETAIL_MAX_CHARS`).  A structural failure
            wins over any content failures in the same response (broken
            framing makes the content signal unreliable anyway).  Note that a
            message mixing successfully parsed and unparsed tool calls still
            classifies as a CONTENT failure — whether to act on it (versus
            proceeding with the valid calls) is the caller's policy.
    """
    if not termination.is_clean:
        return (
            ParseFailureKind.STRUCTURAL,
            "response did not terminate cleanly "
            f"(termination={termination.value}): expected the renderer's stop signal "
            "or EOS, so the message framing is broken",
        )
    unparsed = message.get("unparsed_tool_calls") or []
    if unparsed:
        detail = "\n".join(tc.error for tc in unparsed)
        return (ParseFailureKind.CONTENT, detail[:PARSE_FAILURE_DETAIL_MAX_CHARS])
    return None
