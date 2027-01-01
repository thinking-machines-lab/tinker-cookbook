"""
Base types, utilities, and abstract Renderer class for message rendering.

Use viz_sft_dataset to visualize the output of different renderers. E.g.,
    python -m tinker_cookbook.supervised.viz_sft_dataset dataset_path=Tulu3Builder renderer_name=role_colon
"""

import io
import json
import logging
import pickle
import re
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import (
    Any,
    Literal,
    Protocol,
    Union,
)

import tinker
import torch
from PIL import Image

from tinker_cookbook.exceptions import RendererError
from tinker_cookbook.messages import (
    AudioPart as AudioPart,
)
from tinker_cookbook.messages import (
    Content as Content,
)
from tinker_cookbook.messages import (
    ContentPart as ContentPart,
)
from tinker_cookbook.messages import (
    ImagePart as ImagePart,
)
from tinker_cookbook.messages import (
    Message as Message,
)
from tinker_cookbook.messages import (
    Role as Role,
)
from tinker_cookbook.messages import (
    StrictBase as StrictBase,
)
from tinker_cookbook.messages import (
    TextPart as TextPart,
)
from tinker_cookbook.messages import (
    ThinkingPart as ThinkingPart,
)
from tinker_cookbook.messages import (
    ToolCall as ToolCall,
)
from tinker_cookbook.messages import (
    ToolSpec as ToolSpec,
)
from tinker_cookbook.messages import (
    UnparsedToolCall as UnparsedToolCall,
)
from tinker_cookbook.messages import (
    content_to_jsonable as content_to_jsonable,
)
from tinker_cookbook.messages import (
    ensure_list as ensure_list,
)
from tinker_cookbook.messages import (
    ensure_text as ensure_text,
)
from tinker_cookbook.messages import (
    format_content_as_string as format_content_as_string,
)
from tinker_cookbook.messages import (
    get_text_content as get_text_content,
)
from tinker_cookbook.messages import (
    message_to_jsonable as message_to_jsonable,
)
from tinker_cookbook.renderers._legacy import (
    PARSE_FAILURE_DETAIL_MAX_CHARS as PARSE_FAILURE_DETAIL_MAX_CHARS,
)
from tinker_cookbook.renderers._legacy import ParseFailureKind as ParseFailureKind
from tinker_cookbook.renderers._legacy import ParseTermination as ParseTermination
from tinker_cookbook.renderers._legacy import TrainOnWhat as TrainOnWhat
from tinker_cookbook.renderers._legacy import classify_parse_failure as classify_parse_failure
from tinker_cookbook.tokenizer_utils import Tokenizer, encode_without_special_tokens

logger = logging.getLogger(__name__)


# Tool types are based on kosong (https://github.com/MoonshotAI/kosong).


# Container for a part of a multimodal message content.
# Tool calls live exclusively in message["tool_calls"] / message["unparsed_tool_calls"].


# Streaming types to enable incremental parsing of model output for real-time display.


@dataclass
class StreamingMessageHeader:
    """Emitted at the start of a new message during streaming.

    This signals that a new message is beginning and provides the author info.
    """

    role: str
    name: str | None = None


@dataclass
class StreamingTextDelta:
    """Incremental text content during streaming.

    Contains only the new text since the last delta, not the accumulated text.
    The recipient should concatenate deltas to build the full content.
    """

    text: str
    content_index: int = 0
    """Index of this content block within the message. Increments when content type changes."""


@dataclass
class StreamingThinkingDelta:
    """Incremental thinking/reasoning content during streaming.

    Contains only the new thinking text since the last delta.
    """

    thinking: str
    content_index: int = 0
    """Index of this content block within the message. Increments when content type changes."""


# Union of all streaming update types.
# A streaming parser yields these in sequence:
# 1. StreamingMessageHeader (once at start)
# 2. StreamingTextDelta / StreamingThinkingDelta (as content arrives)
# 3. Message (once at end, containing the complete parsed message)
MessageDelta = Union[StreamingMessageHeader, StreamingTextDelta, StreamingThinkingDelta, "Message"]


# Unicode replacement character - indicates incomplete/invalid UTF-8 sequence
_REPLACEMENT_CHAR = "\ufffd"


@dataclass
class Utf8TokenDecoder:
    """Handles incremental UTF-8 decoding from tokens.

    Tokens can split multi-byte UTF-8 sequences (e.g., a 3-byte character
    might be split across 2 tokens). This class buffers tokens until a
    valid UTF-8 string can be decoded.

    Detection strategy:
    1. Try decoding all pending + new tokens
    2. If result contains trailing U+FFFD (replacement char), it's incomplete
    3. Scan backwards to find longest prefix without trailing replacement chars
    4. Emit that prefix, buffer the rest

    This handles tiktoken-style tokenizers that return replacement chars
    instead of throwing exceptions for incomplete UTF-8.
    """

    tokenizer: "Tokenizer"
    _pending_tokens: list[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self._pending_tokens is None:
            self._pending_tokens = []

    # Max tokens to try removing from the end when looking for decodable prefix.
    # UTF-8 chars are max 4 bytes, tokens typically 1-4 bytes each,
    # so 8 tokens is plenty to cover any incomplete trailing sequence.
    _MAX_TRAILING_TOKENS_TO_TRY: int = 8

    def _is_valid_decode(self, text: str) -> bool:
        """Check if decoded text represents a complete UTF-8 sequence.

        Returns False if the text ends with a replacement character,
        which indicates an incomplete multi-byte sequence that needs
        more tokens to complete.
        """
        return not text.endswith(_REPLACEMENT_CHAR)

    def decode(self, tokens: list[int]) -> str | None:
        """Decode tokens to string, buffering incomplete UTF-8 sequences.

        Args:
            tokens (list[int]): New token IDs to decode.

        Returns:
            str | None: Decoded string if complete UTF-8 sequences are
                available, None if all tokens were buffered (incomplete
                sequence).
        """
        self._pending_tokens.extend(tokens)

        # Try to decode all pending tokens (common case)
        try:
            text = str(self.tokenizer.decode(self._pending_tokens))
            if self._is_valid_decode(text):
                self._pending_tokens = []
                return text
            # Has trailing replacement chars - fall through to find valid prefix
        except Exception:
            pass

        # Scan backwards to find longest decodable prefix without replacement chars.
        # We only need to try removing a few tokens since UTF-8 sequences are at
        # most 4 bytes and tokens are typically 1-4 bytes each.
        for remove in range(
            1, min(len(self._pending_tokens), self._MAX_TRAILING_TOKENS_TO_TRY) + 1
        ):
            prefix = self._pending_tokens[:-remove]
            if not prefix:
                break
            try:
                text = str(self.tokenizer.decode(prefix))
                if self._is_valid_decode(text):
                    self._pending_tokens = self._pending_tokens[-remove:]
                    return text
            except Exception:
                continue

        # All tokens buffered - need more data
        return None

    def flush(self) -> str:
        """Force decode any remaining tokens.

        Call this at end of stream. May produce replacement characters
        for incomplete sequences.
        """
        if not self._pending_tokens:
            return ""
        try:
            text = str(self.tokenizer.decode(self._pending_tokens))
        except Exception:
            # Last resort: decode with errors='replace' behavior
            # Most tokenizers handle this, but fall back to empty string
            text = ""
        self._pending_tokens = []
        return text

    def reset(self) -> None:
        """Clear any buffered tokens."""
        self._pending_tokens = []

    def has_pending(self) -> bool:
        """Check if there are buffered tokens waiting for more data."""
        return len(self._pending_tokens) > 0


# =============================================================================
# Streaming Parsers
# =============================================================================


def _longest_matching_suffix_prefix(text: str, tag: str) -> int:
    """Find longest suffix of text that matches a prefix of tag.

    This is used during streaming to determine how many characters at the end
    of accumulated text might be the beginning of a tag, and thus shouldn't
    be emitted yet.

    Args:
        text: The accumulated text to check.
        tag: The tag we're looking for (e.g., "<think>").

    Returns:
        Length of the longest suffix of text that matches a prefix of tag.

    Examples:
        >>> _longest_matching_suffix_prefix("hello", "<think>")
        0  # no suffix matches any prefix
        >>> _longest_matching_suffix_prefix("hello<", "<think>")
        1  # "<" matches prefix "<"
        >>> _longest_matching_suffix_prefix("hello<th", "<think>")
        3  # "<th" matches prefix "<th"
        >>> _longest_matching_suffix_prefix("hello<thx", "<think>")
        0  # "<thx" doesn't match any prefix of "<think>"
    """
    max_check = min(len(text), len(tag) - 1)  # -1 because full tag would be found, not buffered
    for length in range(max_check, 0, -1):
        if text.endswith(tag[:length]):
            return length
    return 0


@dataclass
class StreamingParser:
    """Base streaming parser for incremental token-to-delta conversion.

    Handles the generic plumbing shared by all streaming parsers:
    - Token-by-token feeding with end-token detection
    - UTF-8 decoding across token boundaries
    - Header emission on first content
    - Final message construction via callback

    Subclasses override ``_emit_deltas`` to implement model-specific parsing
    (e.g., detecting ``<think>`` tags for reasoning models).

    Usage::

        parser = StreamingParser(tokenizer, end_token, parse_final_response)
        for token in response_tokens:
            for delta in parser.feed(token):
                # Handle delta
        for delta in parser.finish():
            # Handle final deltas including complete Message
    """

    tokenizer: "Tokenizer"
    end_message_token: int
    parse_final_response: Callable[[list[int]], tuple["Message", "ParseTermination"]]

    _utf8_decoder: Utf8TokenDecoder = field(init=False)
    _accumulated_text: str = field(init=False, default="")
    _header_emitted: bool = field(init=False, default=False)
    _content_index: int = field(init=False, default=0)
    _last_emitted_pos: int = field(init=False, default=0)
    _finished: bool = field(init=False, default=False)
    _all_tokens: list[int] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._utf8_decoder = Utf8TokenDecoder(self.tokenizer)
        self._accumulated_text = ""
        self._header_emitted = False
        self._content_index = 0
        self._last_emitted_pos = 0
        self._finished = False
        self._all_tokens = []

    def feed(self, token: int) -> Iterator["MessageDelta"]:
        """Feed a single token and yield any resulting deltas."""
        if self._finished:
            return

        self._all_tokens.append(token)

        if token == self.end_message_token:
            self._finished = True
            return

        decoded = self._utf8_decoder.decode([token])
        if decoded is None:
            return

        self._accumulated_text += decoded

        if not self._header_emitted:
            self._header_emitted = True
            yield StreamingMessageHeader(role="assistant")

        yield from self._emit_deltas()

    def _emit_deltas(self) -> Iterator["MessageDelta"]:
        """Emit deltas for any new content since last emission.

        The base implementation emits all new text as StreamingTextDelta.
        Subclasses override this to handle model-specific markup.
        """
        text = self._accumulated_text
        pos = self._last_emitted_pos
        if pos < len(text):
            new_text = text[pos:]
            if new_text:
                yield StreamingTextDelta(text=new_text, content_index=self._content_index)
            self._last_emitted_pos = len(text)

    def _emit_remaining(self) -> Iterator["MessageDelta"]:
        """Emit any remaining buffered content at end of stream.

        The base implementation emits remaining text as StreamingTextDelta.
        Subclasses override this for type-aware emission (e.g., thinking vs text).
        """
        text = self._accumulated_text
        pos = self._last_emitted_pos
        if pos < len(text):
            remaining = text[pos:]
            if remaining:
                yield StreamingTextDelta(text=remaining, content_index=self._content_index)

    def finish(self) -> Iterator["MessageDelta"]:
        """Finish parsing and yield any remaining content plus final Message.

        Call this after all tokens have been fed.
        """
        remaining = self._utf8_decoder.flush()
        if remaining:
            self._accumulated_text += remaining

        if not self._header_emitted:
            self._header_emitted = True
            yield StreamingMessageHeader(role="assistant")

        yield from self._emit_remaining()

        message, _termination = self.parse_final_response(self._all_tokens)
        yield message

    def reset(self) -> None:
        """Reset parser state for reuse."""
        self._utf8_decoder.reset()
        self._accumulated_text = ""
        self._header_emitted = False
        self._content_index = 0
        self._last_emitted_pos = 0
        self._finished = False
        self._all_tokens = []


# Tags used by reasoning models (Qwen3, Kimi K2, DeepSeek, etc.)
_THINK_OPEN_TAG = "<think>"
_THINK_CLOSE_TAG = "</think>"


@dataclass
class ReasoningStreamingParser(StreamingParser):
    """Streaming parser for models that use ``<think>...</think>`` reasoning blocks.

    Extends StreamingParser with a state machine that detects ``<think>`` and
    ``</think>`` tag boundaries, emitting StreamingThinkingDelta for reasoning
    content and StreamingTextDelta for regular content. Handles partial tags
    that may be split across token boundaries.

    Used by renderers for Qwen3, Kimi K2, and other models that follow the
    ``<think>...</think>`` convention for chain-of-thought reasoning.
    """

    _in_thinking: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self._in_thinking = False

    def _emit_deltas(self) -> Iterator["MessageDelta"]:
        """Emit deltas with <think>/</think> tag awareness."""
        text = self._accumulated_text
        pos = self._last_emitted_pos

        while pos < len(text):
            if not self._in_thinking:
                # Look for <think> tag
                think_start = text.find(_THINK_OPEN_TAG, pos)
                if think_start == -1:
                    # No <think> tag found - emit text up to a safe point.
                    # Keep any trailing chars that could be the start of "<think>".
                    suffix_from_pos = text[pos:]
                    keep = _longest_matching_suffix_prefix(suffix_from_pos, _THINK_OPEN_TAG)
                    safe_end = len(text) - keep
                    if safe_end > pos:
                        new_text = text[pos:safe_end]
                        if new_text:
                            yield StreamingTextDelta(
                                text=new_text, content_index=self._content_index
                            )
                        self._last_emitted_pos = safe_end
                    break
                elif think_start > pos:
                    # Emit text before <think>
                    new_text = text[pos:think_start]
                    if new_text:
                        yield StreamingTextDelta(text=new_text, content_index=self._content_index)
                    pos = think_start

                if text[pos:].startswith(_THINK_OPEN_TAG):
                    # Enter thinking mode
                    self._in_thinking = True
                    self._content_index += 1
                    pos += len(_THINK_OPEN_TAG)
                    self._last_emitted_pos = pos
            else:
                # In thinking mode - look for </think>
                think_end = text.find(_THINK_CLOSE_TAG, pos)
                if think_end == -1:
                    # No </think> found - emit thinking up to safe point.
                    # Keep any trailing chars that could be the start of "</think>".
                    suffix_from_pos = text[pos:]
                    keep = _longest_matching_suffix_prefix(suffix_from_pos, _THINK_CLOSE_TAG)
                    safe_end = len(text) - keep
                    if safe_end > pos:
                        new_thinking = text[pos:safe_end]
                        if new_thinking:
                            yield StreamingThinkingDelta(
                                thinking=new_thinking, content_index=self._content_index
                            )
                        self._last_emitted_pos = safe_end
                    break
                else:
                    # Emit thinking before </think>
                    new_thinking = text[pos:think_end]
                    if new_thinking:
                        yield StreamingThinkingDelta(
                            thinking=new_thinking, content_index=self._content_index
                        )
                    # Exit thinking mode
                    self._in_thinking = False
                    self._content_index += 1
                    pos = think_end + len(_THINK_CLOSE_TAG)
                    self._last_emitted_pos = pos

    def _emit_remaining(self) -> Iterator["MessageDelta"]:
        """Emit remaining content, respecting thinking state."""
        text = self._accumulated_text
        pos = self._last_emitted_pos
        if pos < len(text):
            remaining = text[pos:]
            if self._in_thinking:
                if remaining:
                    yield StreamingThinkingDelta(
                        thinking=remaining, content_index=self._content_index
                    )
            else:
                if remaining:
                    yield StreamingTextDelta(text=remaining, content_index=self._content_index)

    def reset(self) -> None:
        """Reset parser state for reuse."""
        super().reset()
        self._in_thinking = False


# NOTE: we use a broad type definition for the role to be flexible
# Common roles are "user", "assistant", "system", "tool"

# Content is a string or a list of parts


@dataclass
class RenderContext:
    """
    Context passed to render_message for rendering a single message.

    This allows renderers to access information about the message's position
    in the conversation without changing the render_message signature for
    each new piece of context needed.
    """

    idx: int
    """Index of the message in the conversation (0-based)."""

    is_last: bool
    """Whether this is the last message in the conversation."""

    prev_message: Message | None = None
    """The previous message in the conversation, if any."""

    next_message: Message | None = None
    """The next message in the conversation, if any.

    Used by renderers whose templates look ahead — e.g. Qwen3.5-family tool-response
    grouping closes the shared user block only after the final consecutive tool
    message. None for the last message or when a message is rendered standalone.
    """

    last_user_index: int = -1
    """Index of the last user message in the conversation. -1 if no user messages.

    This is computed by the base build_generation_prompt/build_supervised_example
    and used by renderers like Qwen3.5 that need to treat assistant messages
    differently based on whether they come before or after the last user message.
    """

    in_last_assistant_turn: bool = False
    """Whether this message belongs to the turn the model is being asked to produce.

    Distinct from ``is_last``, which is literally the final message. A turn can span several
    messages -- an assistant message, a tool response, the assistant's follow-up -- so a
    renderer that keeps reasoning in the produced turn while stripping it from history has to
    ask about the turn, not the message. ``_last_assistant_turn_start_index`` says where it starts.
    """


def has_thinking(content: Content) -> bool:
    """Whether content carries reasoning, in either shape it can arrive in.

    Structured content carries a ThinkingPart; a string carries an opening ``<think>``,
    closed or not. Renderers ask this to decide whether to write the empty block their
    template puts on a turn that did not reason.
    """
    if isinstance(content, list):
        return any(p["type"] == "thinking" for p in content)
    return "<think>" in content


def remove_thinking(parts: list[ContentPart]) -> list[ContentPart]:
    """Filter out ThinkingPart elements from a content part list.

    Args:
        parts (list[ContentPart]): List of content parts that may include
            ThinkingPart elements.

    Returns:
        list[ContentPart]: A new list with all ThinkingPart elements removed.
    """
    return [p for p in parts if p["type"] != "thinking"]


def _parse_tool_call_json(tool_call_str: str, raw_text: str) -> ToolCall | UnparsedToolCall:
    """Parse tool call JSON. Returns UnparsedToolCall on failure."""
    try:
        tool_call = json.loads(tool_call_str.strip())
    except json.JSONDecodeError as e:
        return UnparsedToolCall(raw_text=raw_text, error=f"Invalid JSON: {e}")

    if not isinstance(tool_call, dict):
        return UnparsedToolCall(raw_text=raw_text, error="Tool call is not a JSON object")

    name = tool_call.get("name")
    arguments = tool_call.get("arguments")
    tool_id = tool_call.get("id")

    if not isinstance(name, str):
        return UnparsedToolCall(raw_text=raw_text, error="Missing or invalid 'name' field")
    if not isinstance(arguments, dict):
        return UnparsedToolCall(raw_text=raw_text, error="Missing or invalid 'arguments' field")

    if tool_id is not None and not isinstance(tool_id, str):
        tool_id = None

    # TODO: arguments is already a dict from json.loads above, but ToolCall.FunctionBody.arguments
    # expects a JSON string. This round-trip (loads then dumps) is wasteful. Consider changing
    # FunctionBody.arguments to accept dict directly, or parse tool calls more lazily.
    # We may want to revisit the decision to store arguments as unparsed JSON string.
    return ToolCall(
        function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)),
        id=tool_id,
    )


def parse_content_blocks(
    content: str,
) -> tuple[list[ContentPart], list[ToolCall | UnparsedToolCall]] | None:
    """
    Parse a string with <think>...</think> and <tool_call>...</tool_call> tags.

    Handles interleaved thinking, tool call, and text blocks. Content parts
    (ThinkingPart, TextPart) are returned in the first element; tool calls
    (ToolCall, UnparsedToolCall) are returned separately in the second element,
    preserving their relative order.

    Whitespace in non-tool-call regions is preserved exactly - roundtrip
    (parse then render) is identity for the content parts.

    Args:
        content (str): String potentially containing ``<think>`` and/or
            ``<tool_call>`` blocks.

    Returns:
        tuple[list[ContentPart], list[ToolCall | UnparsedToolCall]] | None:
            A ``(content_parts, tool_calls)`` tuple, or None if no special
            tags are found. ``content_parts`` contains only ThinkingPart and
            TextPart. ``tool_calls`` contains ToolCall and UnparsedToolCall
            in order.

    Example:
        >>> parse_content_blocks("<think>step 1</think>answer<tool_call>{...}</tool_call>more")
        (
            [ThinkingPart(type="thinking", thinking="step 1"),
             TextPart(type="text", text="answer"),
             TextPart(type="text", text="more")],
            [ToolCall(...)],
        )
    """
    if "<think>" not in content and "<tool_call>" not in content:
        return None  # No special blocks, caller should use original string

    parts: list[ContentPart] = []
    tool_calls: list[ToolCall | UnparsedToolCall] = []
    pos = 0

    # Pattern to find both <think>...</think> and <tool_call>...</tool_call> blocks
    pattern = re.compile(r"<think>(.*?)</think>|<tool_call>(.*?)</tool_call>", re.DOTALL)

    for match in pattern.finditer(content):
        # Add any text before this block (preserve whitespace for identity roundtrip)
        text_before = content[pos : match.start()]
        if text_before:  # Skip only truly empty strings
            parts.append(TextPart(type="text", text=text_before))

        if match.group(1) is not None:
            # This is a <think> block
            thinking = match.group(1)
            if thinking:  # Skip empty thinking blocks
                parts.append(ThinkingPart(type="thinking", thinking=thinking))
        else:
            # This is a <tool_call> block — goes into separate tool_calls list
            tool_call_json = match.group(2)
            raw_text = match.group(0)  # Full match including tags
            tool_calls.append(_parse_tool_call_json(tool_call_json, raw_text))

        pos = match.end()

    # Add any remaining text after the last block
    remaining = content[pos:]
    if remaining:  # Skip only truly empty strings
        parts.append(TextPart(type="text", text=remaining))

    return parts, tool_calls


def parse_think_blocks(content: str) -> list[ContentPart] | None:
    """
    Parse a string with only <think>...</think> tags into ThinkingPart/TextPart list.

    This is a simpler version of parse_content_blocks for renderers that use
    non-standard tool call formats (like DeepSeek's <｜tool▁calls▁begin｜>).

    Whitespace is preserved exactly - roundtrip (parse then render) is identity.

    Args:
        content (str): String potentially containing ``<think>...</think>``
            blocks.

    Returns:
        list[ContentPart] | None: List of ThinkingPart and TextPart in order,
            or None if no ``<think>`` tags are found.
    """
    if "<think>" not in content:
        return None

    parts: list[ContentPart] = []
    pos = 0
    pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL)

    for match in pattern.finditer(content):
        text_before = content[pos : match.start()]
        if text_before:  # Skip only truly empty strings
            parts.append(TextPart(type="text", text=text_before))

        thinking = match.group(1)
        if thinking:  # Skip empty thinking blocks
            parts.append(ThinkingPart(type="thinking", thinking=thinking))

        pos = match.end()

    remaining = content[pos:]
    if remaining:  # Skip only truly empty strings
        parts.append(TextPart(type="text", text=remaining))

    return parts


UNTERMINATED_TOOL_BLOCK_ERROR = "unterminated tool block"
"""Error-string prefix used by :func:`detect_unterminated_tool_block` (and the
per-renderer detection built on it), so callers can recognize this failure
mode among ``unparsed_tool_calls`` entries."""


def detect_unterminated_tool_block(
    content: str, open_marker: str, close_marker: str
) -> UnparsedToolCall | None:
    """Detect a tool block that was opened but never closed.

    A response can terminate cleanly (stop token present) while a tool block
    inside it is left unterminated — e.g. the open marker appears but the
    close marker never follows.  Renderer regexes only match complete blocks,
    so without explicit detection such a response silently degrades to plain
    text and the tool-call intent is lost.  Renderers with a tool-block syntax
    call this after their normal tool parsing and append the result to
    ``message["unparsed_tool_calls"]``, turning the silent degradation into a
    recoverable :attr:`ParseFailureKind.CONTENT` failure.

    Args:
        content (str): The decoded response content (before any stripping).
        open_marker (str): The tool-block opening marker.
        close_marker (str): The corresponding closing marker.  Must not
            contain ``open_marker`` as a substring (and vice versa).

    Returns:
        UnparsedToolCall | None: An entry describing the dangling block (its
            ``raw_text`` is the content from the last unmatched open marker),
            or ``None`` when every open marker is balanced by a close marker.
    """
    opens = content.count(open_marker)
    if opens == 0 or opens <= content.count(close_marker):
        return None
    return UnparsedToolCall(
        raw_text=content[content.rfind(open_marker) :][:PARSE_FAILURE_DETAIL_MAX_CHARS],
        error=(
            f"{UNTERMINATED_TOOL_BLOCK_ERROR}: '{open_marker}' opened without a "
            f"matching '{close_marker}'"
        ),
    )


def _tool_call_payload(tool_call: ToolCall) -> dict[str, object]:
    """Minimal JSON payload for embedding in <tool_call> blocks."""
    # Convert from nested structure to flat format for compatibility
    return {
        "name": tool_call.function.name,
        "arguments": json.loads(tool_call.function.arguments),
    }


@dataclass(frozen=True)
class RenderedMessage:
    """
    Container for parts of a rendered message, structured for loss masking.

    A rendered message is split into header and output to control which tokens receive
    training loss. In the simplest case (where the full conversation is formed by
    concatenation), building a supervised example from messages [m_0, ..., m_{n-1}]
    produces:

        tokens = BOS + header_0 + output_0 + header_1 + output_1 + ... + header_{n-1} + output_{n-1}

    However, some renderers modify this structure. For example, Qwen3Renderer strips
    thinking blocks from historical assistant messages. Such renderers must override
    build_supervised_example to match their build_generation_prompt behavior.

    Attributes:
        output: What the model generates for this turn: the message text/images plus
            end-of-turn tokens. This is the trainable portion.
            Examples: " Hello world\\\\n\\\\n" (RoleColon), "Hello world<|eot_id|>" (Llama3).
        header: Role identifier and delimiters that introduce the turn. This is what the
            model sees but does not generate.
            Examples: "User:" (RoleColon), "<|start_header_id|>user<|end_header_id|>\\\\n\\\\n" (Llama3).
            Typically receives zero training weight.
        stop_overlap: Edge case field for formats where the stop sequence spans message
            boundaries. Most renderers (Llama3, Qwen3, DeepSeek, etc.) don't use this—their
            stop tokens are included in output.

            Only RoleColonRenderer uses this. Its stop sequence is "\\\\n\\\\nUser:", where "\\\\n\\\\n"
            ends the output but "User:" would duplicate the next message's header. To avoid
            duplication, "User:" is stored here and only appended for the last message in
            supervised training. The name "stop_overlap" reflects that these tokens are the
            overlap between the stop sequence and the next message's header.
    """

    output: list[tinker.ModelInputChunk]
    """What the model generates for this turn."""

    header: tinker.EncodedTextChunk | None = None
    """Role identifier and delimiters that introduce the turn."""

    stop_overlap: tinker.EncodedTextChunk | None = None
    """Tokens that overlap between stop sequence and next message's header."""


def _unpickle_renderer(
    renderer_name: str, model_name: str, has_image_processor: bool
) -> "Renderer":
    """Reconstruct a Renderer from its name and model name.

    Called by pickle to deserialize Renderer instances. Uses cached tokenizer/image_processor
    so reconstruction cost is negligible after first call.
    """
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.renderers._legacy import get_tokenizer

    tokenizer = get_tokenizer(model_name)
    image_processor = None
    if has_image_processor:
        from tinker_cookbook.image_processing_utils import get_image_processor

        image_processor = get_image_processor(model_name)
    return get_renderer(renderer_name, tokenizer, image_processor, model_name=model_name)


class Renderer(ABC):
    """
    Abstract base class for rendering message lists into training and sampling prompts.

    Subclasses must implement:
    - get_stop_sequences(): Return stop tokens/strings for sampling
    - render_message(): Break a message into header/output/stop_overlap components
    - parse_response(): Convert sampled tokens back into a Message

    The default build_generation_prompt and build_supervised_example implementations
    assume simple concatenation of rendered messages. Override these if your renderer
    modifies the conversation structure (e.g., stripping thinking blocks from history).

    Pickle support: Renderers created via ``get_renderer()`` are automatically pickleable.
    On deserialization, the tokenizer and image processor are reconstructed from cached
    loaders, so the cost is negligible. Renderers created directly (not via ``get_renderer()``)
    must set ``_renderer_name`` and ``_model_name`` manually to be pickleable.

    Implementations of ``EnvGroupBuilder`` must be pickleable to support distributed rollout
    execution. Since many builders store a Renderer, this pickle support is critical.
    """

    tokenizer: Tokenizer

    disables_thinking: bool = False
    """Whether this renderer's generation prompt closes the think block.

    A closed block tells the model not to reason::

        qwen3                   ...assistant\\n<think>\\n                 open, so False
        qwen3_disable_thinking  ...assistant\\n<think>\\n\\n</think>\\n\\n  closed, so True

    Set it on any renderer that does that. Forgetting is caught by
    ``test_a_turn_that_reasoned_is_never_trained_after_a_prompt_it_cannot_follow``.

    DeepSeek's non-thinking renderer does not set it and does not need to: it strips reasoning
    out of the content, so its render already matches its prompt.
    """

    # Pickle metadata — set by get_renderer() via _stamp_pickle_metadata().
    # Class-level defaults ensure these exist even when subclasses bypass super().__init__().
    _renderer_name: str | None = None
    _model_name: str | None = None
    _has_image_processor: bool = False

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer

    def __reduce__(self) -> tuple:
        """Enable pickling by storing only (renderer_name, model_name, has_image_processor).

        On unpickling, the Renderer is reconstructed via get_renderer() with a
        cached tokenizer, so the cost is negligible.
        """
        renderer_name = getattr(self, "_renderer_name", None)
        model_name = getattr(self, "_model_name", None)
        has_image_processor = getattr(self, "_has_image_processor", False)
        if renderer_name is None or model_name is None:
            raise pickle.PicklingError(
                f"Cannot pickle {type(self).__name__}: _renderer_name or _model_name not set. "
                "Renderers must be created via get_renderer() to be pickleable, "
                "or set _renderer_name and _model_name manually."
            )
        return (
            _unpickle_renderer,
            (renderer_name, model_name, has_image_processor),
        )

    @property
    def has_extension_property(self) -> bool:
        """Whether this renderer satisfies the sequence extension property.

        A renderer has the extension property if, for any multi-turn conversation,
        calling build_generation_prompt at each successive assistant turn produces
        token sequences where each is a prefix of the next. This enables:
        - Merging multiple timesteps into a single training datum
        - KV-cache reuse during sampling
        - O(T) compute scaling instead of O(T^2) for T-turn trajectories

        Renderers that strip thinking blocks from history (like Qwen3Renderer with
        strip_thinking_from_history=True) do NOT have this property because the
        observation at timestep 2 is not a prefix of timestep 1's full sequence.

        See the Tinker documentation on sequence extension for details.
        """
        return False

    @property
    def _bos_tokens(self) -> list[int]:
        return []

    @abstractmethod
    def get_stop_sequences(self) -> list[str] | list[int]:
        """Return stop token IDs or strings that signal end-of-generation for the model."""
        ...

    @abstractmethod
    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        """
        Render a single message into its header/output/stop_overlap components.

        This method breaks down a message into parts for loss masking. See RenderedMessage
        for detailed semantics of each component.

        Args:
            message (Message): The message to render.
            ctx (RenderContext): Context about the message's position in the
                conversation, including index, is_last flag, and prev_message.

        Returns:
            RenderedMessage: Container with header, output, and optionally
                stop_overlap components for loss masking.
        """
        ...

    @abstractmethod
    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        """
        Parse sampled tokens back into a Message.

        Args:
            response (list[int]): Token IDs returned from sampling.

        Returns:
            tuple[Message, ParseTermination]: A ``(message, termination)`` tuple.
                ``termination`` is an explicit signal — see :class:`ParseTermination`.
                A best-effort ``Message`` is always returned, even on
                ``MALFORMED``, so callers can still log / display partial output.
        """
        ...

    supports_streaming: bool = False
    """Whether this renderer supports streaming response parsing.

    Renderers that set this to True get a default parse_response_streaming
    implementation using ReasoningStreamingParser. They must also define
    ``_end_message_token`` and ``_parse_response_for_streaming``.
    """

    def _normalize_response_tokens(self, response: list[int]) -> list[int]:
        """Normalize sampled response tokens before parsing.

        Subclasses that prefill tokens in build_generation_prompt (e.g. <think>)
        should override this to restore the prefilled tokens so that parse_response
        and parse_response_streaming see a complete token sequence.

        The default implementation is the identity function.
        """
        return response

    @property
    def _end_message_token(self) -> int:
        """The token ID that marks the end of a message.

        Must be overridden by subclasses that set supports_streaming = True.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define _end_message_token to support streaming"
        )

    def _parse_response_for_streaming(
        self, response: list[int]
    ) -> tuple[Message, ParseTermination]:
        """Parse response for streaming, always applying full content parsing.

        Unlike parse_response which may short-circuit on missing stop token,
        this always parses content blocks from the response. This ensures
        the final Message emitted by streaming is complete even for truncated
        responses.

        The default delegates to parse_response. Subclasses should override
        if their parse_response short-circuits on missing stop token.
        """
        return self.parse_response(response)

    def parse_response_streaming(self, response: list[int]) -> Iterator[MessageDelta]:
        """Parse response tokens with streaming, yielding incremental deltas.

        This enables real-time display of model output by yielding partial
        content as tokens arrive, rather than waiting for the complete response.

        Renderers that set ``supports_streaming = True`` get a default
        implementation using ReasoningStreamingParser. Others raise
        NotImplementedError.

        Args:
            response (list[int]): Token IDs from the model.

        Yields:
            StreamingMessageHeader: Once at the start of the message.
            StreamingTextDelta: Incremental text content.
            StreamingThinkingDelta: Incremental thinking/reasoning content.
            Message: The complete parsed message at the end.
        """
        if not self.supports_streaming:
            raise NotImplementedError(
                f"{type(self).__name__} does not support streaming response parsing"
            )
        response = self._normalize_response_tokens(response)
        parser = ReasoningStreamingParser(
            tokenizer=self.tokenizer,
            end_message_token=self._end_message_token,
            parse_final_response=self._parse_response_for_streaming,
        )
        for token in response:
            yield from parser.feed(token)
        yield from parser.finish()

    def to_openai_message(self, message: Message) -> dict:
        """
        Convert a Message to OpenAI chat completions API format.

        The returned object can be passed into the transformers library's
        apply_chat_template function, which is useful for testing purposes.

        It's also useful for querying models that are being served through
        OpenAI-compatible APIs (OpenRouter, vLLM, etc.).

        The base implementation handles:
        - Basic role/content conversion
        - tool_calls conversion from ToolCall objects to OpenAI dict format
        - tool_call_id and name for tool response messages

        Subclasses should override this to handle model-specific features like
        reasoning_content for thinking models.

        Args:
            message (Message): The Message to convert.

        Returns:
            dict: A dict in OpenAI API message format.
        """
        result: dict = {"role": message["role"]}

        # Handle content
        content = message["content"]
        if isinstance(content, str):
            result["content"] = content
        else:
            # Structured content with ThinkingPart/TextPart/etc.
            # Base implementation: concatenate text parts, render thinking as <think> tags
            # TODO: Add proper support for ImagePart by converting to OpenAI-style content parts
            # (list of {"type": "image_url", "image_url": {...}} dicts)
            parts = []
            for p in content:
                if p["type"] == "text":
                    parts.append(p["text"])
                elif p["type"] == "thinking":
                    parts.append(f"<think>{p['thinking']}</think>")
                elif p["type"] == "image":
                    raise NotImplementedError(
                        "to_openai_message does not support ImagePart content. "
                        "Images would be silently dropped, leading to incorrect HF template "
                        "comparisons or OpenAI API calls. Use build_generation_prompt for VL models."
                    )
            result["content"] = "".join(parts)

        # Handle tool_calls (convert ToolCall objects to OpenAI format)
        if "tool_calls" in message and message["tool_calls"]:  # noqa: RUF019
            result["tool_calls"] = [
                {
                    "type": "function",
                    "id": tc.id,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message["tool_calls"]
            ]

        # Handle tool response fields
        if message["role"] == "tool":
            if "tool_call_id" in message:
                result["tool_call_id"] = message["tool_call_id"]
            if "name" in message:
                result["name"] = message["name"]

        return result

    def create_conversation_prefix_with_tools(
        self, tools: list[ToolSpec], system_prompt: str = ""
    ) -> list[Message]:
        """Create message(s) with tool specifications to prepend to conversations.

        Returns one or more messages to prepend to the conversation. This is the
        standard way to add tools - the returned messages should be placed at the
        start of your message list before user/assistant messages.

        Args:
            tools (list[ToolSpec]): List of tool specifications.
            system_prompt (str): The system prompt content.

        Returns:
            list[Message]: List of messages to prepend to the conversation.

        Raises:
            NotImplementedError: If the renderer doesn't support tool calling.
        """
        raise NotImplementedError

    def _get_generation_suffix(self, role: Role, ctx: RenderContext) -> list[int]:
        """Return tokens to append to the prompt for generation.

        This is called by build_generation_prompt to add the role header that
        precedes the model's response. The default implementation renders an
        empty message and extracts its header tokens.

        Args:
            role: The role to generate (usually "assistant")
            ctx: Context for the generation suffix. Note that ctx.is_last is True
                because we're rendering the header for the final (to-be-generated) message.

        Returns:
            List of token IDs for the role header. Examples in string form:
            - Llama3: "<|start_header_id|>assistant<|end_header_id|>\n\n"
            - Qwen3: "<|im_start|>assistant\n"
            - DeepSeek: "<｜Assistant｜>" (single special token)
        """
        # Default: render an empty message and use its header tokens
        rendered = self.render_message(Message(role=role, content=""), ctx)
        if rendered.header:
            return list(rendered.header.tokens)
        return []

    def build_generation_prompt(
        self, messages: list[Message], role: Role = "assistant", prefill: str | None = None
    ) -> tinker.ModelInput:
        """Convert a message list to a token prompt for sampling.

        Args:
            messages (list[Message]): A list of messages to render.
            role (Role): The role of the partial message to be completed.
                Defaults to ``"assistant"``.
            prefill (str | None): An optional string to prefill in the
                model's generation. Useful for constraining the start of
                the model's output.

        Returns:
            tinker.ModelInput: A ModelInput containing the tokenized prompt.
        """

        chunks: list[tinker.types.ModelInputChunk] = []
        if self._bos_tokens:
            chunks.append(tinker.types.EncodedTextChunk(tokens=self._bos_tokens))

        last_user_idx = max(
            (idx for idx, message in enumerate(messages) if message["role"] == "user"),
            default=-1,
        )

        turn_start = self._last_assistant_turn_start_index(messages)

        for idx, message in enumerate(messages):
            ctx = RenderContext(
                idx=idx,
                is_last=(idx == len(messages) - 1),
                prev_message=messages[idx - 1] if idx > 0 else None,
                next_message=messages[idx + 1] if idx + 1 < len(messages) else None,
                last_user_index=last_user_idx,
                in_last_assistant_turn=idx >= turn_start,
            )
            rendered_message = self.render_message(message, ctx)
            header_chunk = rendered_message.header
            output_chunks = rendered_message.output
            # Skip empty EncodedTextChunks (header or output): the sampler rejects them with
            # a 400 "Chunk N has empty tokens list". An empty header happens e.g. for the
            # second of several consecutive tool messages, which share one turn header.
            if header_chunk and (
                not isinstance(header_chunk, tinker.EncodedTextChunk) or header_chunk.tokens
            ):
                chunks.append(header_chunk)
            chunks.extend(
                [x for x in output_chunks if not isinstance(x, tinker.EncodedTextChunk) or x.tokens]
            )

        suffix_ctx = RenderContext(
            idx=len(messages),
            is_last=True,
            prev_message=messages[-1] if messages else None,
            last_user_index=last_user_idx,
            in_last_assistant_turn=True,
        )
        suffix_tokens = self._get_generation_suffix(role, suffix_ctx)
        if suffix_tokens:
            chunks.append(tinker.types.EncodedTextChunk(tokens=suffix_tokens))

        if prefill:
            chunks.append(
                tinker.types.EncodedTextChunk(
                    tokens=encode_without_special_tokens(self.tokenizer, prefill)
                )
            )
        return tinker.ModelInput(chunks=chunks)

    def build_supervised_examples(
        self,
        messages: list[Message],
        train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_TURN,
    ) -> list[tuple[tinker.ModelInput, torch.Tensor]]:
        """Build tokens and per-token weights for supervised fine-tuning.

        Returns a list of (model_input, weights) tuples. Multiple examples are
        needed when the renderer does not satisfy the extension property: it writes an
        assistant message one way as history and another as the turn being produced, so a
        single sequence cannot show every turn the context it was sampled from. One example
        per trained message can, each ending at the message it trains.

        Args:
            messages (list[Message]): The conversation to render.
            train_on_what (TrainOnWhat): Which parts of the sequence to
                compute loss on.

        Returns:
            list[tuple[tinker.ModelInput, torch.Tensor]]: A list of
                ``(ModelInput, weight_tensor)`` tuples for training.
        """

        if self.has_extension_property:
            return [self.build_supervised_example(messages, train_on_what=train_on_what)]

        match train_on_what:
            case TrainOnWhat.LAST_ASSISTANT_MESSAGE:
                candidates = range(len(messages) - 1, len(messages))
            case TrainOnWhat.LAST_ASSISTANT_TURN:
                candidates = range(self._last_assistant_turn_start_index(messages), len(messages))
            case TrainOnWhat.ALL_ASSISTANT_MESSAGES:
                candidates = range(len(messages))
            case _:
                raise NotImplementedError(
                    f"build_supervised_examples cannot split {train_on_what} for a renderer "
                    "without the extension property: it weights messages that are not turns "
                    "the model produces, so there is no prompt to end each example at."
                )

        return [
            self.build_supervised_example(
                messages[: idx + 1], train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
            )
            for idx in candidates
            if messages[idx]["role"] == "assistant"
        ]

    def build_supervised_example(
        self,
        messages: list[Message],
        train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    ) -> tuple[tinker.ModelInput, torch.Tensor]:
        """
        Build tokens and per-token weights for supervised fine-tuning.

        This default implementation concatenates rendered messages in order. Override
        this method if your build_generation_prompt does anything that breaks the simple
        concatenation assumption—for example, if it strips thinking blocks from history
        (like Qwen3Renderer), injects default system prompts (like KimiK2Renderer), or
        otherwise modifies the token sequence.

        The supervised example tokens should match what build_generation_prompt would
        produce for the same conversation prefix, so the model trains on the same
        distribution it sees at inference time.

        Args:
            messages (list[Message]): A list of messages to render.
            train_on_what (TrainOnWhat): Controls which tokens receive non-zero training weight:
                - LAST_ASSISTANT_MESSAGE: Only the last assistant message
                - LAST_ASSISTANT_TURN: The last assistant message after the last user message
                - ALL_ASSISTANT_MESSAGES: All assistant messages
                - ALL_MESSAGES: All messages (but not headers)
                - ALL_TOKENS: Everything including headers
                - ALL_USER_AND_SYSTEM_MESSAGES: User and system messages only
                - CUSTOMIZED: Use the 'trainable' field on each message

        Returns:
            tuple[tinker.ModelInput, torch.Tensor]: A ``(model_input, weights)``
                tuple where weights is a 1-D float tensor with the same length
                as the total number of tokens.
        """
        # Warn if training on multiple assistant messages with a renderer that doesn't
        # satisfy the extension property. In that case, each assistant message sees a
        # different context prefix, so they should be trained as separate examples.
        # NOTE: This warning only covers ALL_ASSISTANT_MESSAGES. Other modes that train
        # multiple assistant messages (e.g., ALL_MESSAGES, ALL_TOKENS, CUSTOMIZED) should
        # be used with caution when has_extension_property=False.
        if train_on_what == TrainOnWhat.ALL_ASSISTANT_MESSAGES and not self.has_extension_property:
            logger.warning(
                "WARNING: Using train_on_what=ALL_ASSISTANT_MESSAGES with a renderer that "
                "does not satisfy the extension property (has_extension_property=False). "
                "This means earlier assistant messages in the conversation see a different "
                "token prefix than what build_generation_prompt would produce at that turn. "
                "You should instead create separate conversations for each assistant message "
                "and call build_supervised_example with train_on_what=LAST_ASSISTANT_MESSAGE "
                "for each one. See the Tinker documentation on sequence extension for details."
            )

        model_input_chunks_weights: list[tuple[tinker.types.ModelInputChunk, float]] = []
        if self._bos_tokens:
            model_input_chunks_weights.append(
                (tinker.types.EncodedTextChunk(tokens=self._bos_tokens), 0.0)
            )

        last_user_idx = max(
            (idx for idx, message in enumerate(messages) if message["role"] == "user"),
            default=-1,
        )

        turn_start = self._last_assistant_turn_start_index(messages[:-1])

        for idx, message in enumerate(messages):
            if train_on_what == TrainOnWhat.CUSTOMIZED:
                assert "trainable" in message, (
                    "When using CUSTOMIZED train_on_what, each message must have a trainable field: True if loss is applied on this message, False otherwise"
                )
            else:
                assert "trainable" not in message, (
                    "When using non-CUSTOMIZED train_on_what, each message must not have a trainable field. Either change train_on_what to CUSTOMIZED or remove the trainable field from the message"
                )

            is_last_message = idx == len(messages) - 1
            in_last_assistant_turn = idx >= turn_start

            # only apply weight to header if train_on_what is ALL_TOKENS
            ctx = RenderContext(
                idx=idx,
                is_last=is_last_message,
                prev_message=messages[idx - 1] if idx > 0 else None,
                next_message=messages[idx + 1] if idx + 1 < len(messages) else None,
                last_user_index=last_user_idx,
                in_last_assistant_turn=in_last_assistant_turn,
            )
            rendered_message = self.render_message(message, ctx)
            header_part = rendered_message.header
            output_parts = rendered_message.output
            stop_overlap_part = rendered_message.stop_overlap

            header_weight = int(train_on_what == TrainOnWhat.ALL_TOKENS)
            if header_part:
                model_input_chunks_weights += [(header_part, header_weight)]

            output_has_weight = self._output_is_trained(message, ctx, train_on_what)

            model_input_chunks_weights += [
                (output_part, int(output_has_weight)) for output_part in output_parts if output_part
            ]

            # stop_overlap completes the stop sequence for formats like RoleColon (e.g., "User:")
            # Only included for the last message.
            if is_last_message and stop_overlap_part:
                model_input_chunks_weights += [(stop_overlap_part, int(output_has_weight))]

        weights_data = [w for chunk, w in model_input_chunks_weights for _ in range(chunk.length)]
        weights_tensor = torch.tensor(weights_data)

        model_input_chunks = [chunk for chunk, _ in model_input_chunks_weights]
        model_input = tinker.ModelInput(chunks=model_input_chunks)
        return model_input, self._train_after_the_generation_prompt(
            messages, train_on_what, model_input, weights_tensor
        )

    def _train_after_the_generation_prompt(
        self,
        messages: list[Message],
        train_on_what: TrainOnWhat,
        model_input: tinker.ModelInput,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Withhold loss from everything build_generation_prompt would have supplied.

        A renderer whose generation prompt ends in a prefill -- an open ``<think>`` -- leaves
        that prefill on whichever side its header logic puts it, so the model is trained to
        produce a token it is always given. Only the weights move; the tokens are untouched.

        If the render does not start with the prompt, the example is broken: it would train the
        model on a sequence the model is never given. Two things cause that.

        1. A ``disables_thinking`` renderer was given a turn that reasoned. It was told not to
           reason, so the empty block the prompt ends on is missing from the render::

               prompt  ...assistant\\n<think>\\n\\n</think>\\n\\n
               render  ...assistant\\n<think>\\n2+2 is 4\\n</think>\\n\\n4<|im_end|>

           The caller can fix this, by using the thinking renderer or dropping the reasoning,
           so raise and let them choose.

        2. Any other renderer: its own template disagrees with itself. nemotron3 does this
           (#860) -- its prompt ends ``<think>\\n`` but it writes ``<think></think>`` for a turn
           with no reasoning. Nobody calling us can fix someone else's chat template, and
           raising would reject training a thinking renderer on ordinary data with no
           reasoning, so return the weights unchanged as before.
        """
        boundary = self._first_trained_message_index(messages, train_on_what)
        if boundary is None:
            return weights
        if not all(isinstance(c, tinker.types.EncodedTextChunk) for c in model_input.chunks):
            return weights

        prompt = self.build_generation_prompt(messages[:boundary]).to_ints()
        if model_input.to_ints()[: len(prompt)] != prompt:
            if self.disables_thinking:
                raise RendererError(
                    f"{type(self).__name__} has thinking turned off: its generation prompt "
                    "closes the think block, which tells the model not to reason. This turn "
                    "contains reasoning, so training on it would teach the model to reason "
                    "anyway, after being told not to. Either use the thinking version of this "
                    "renderer, or remove the reasoning from this turn."
                )
            return weights

        return torch.cat([torch.zeros(len(prompt)), weights[len(prompt) :]])

    def _output_is_trained(
        self, message: Message, ctx: RenderContext, train_on_what: TrainOnWhat
    ) -> bool:
        """Whether this message's output carries loss.

        The rule a renderer is most likely to need to change: `KimiK2Renderer` wanted a
        different `LAST_ASSISTANT_TURN` and, with this inline in the assembly loop, had to
        copy the whole loop to get it. Override this instead.
        """
        is_assistant = message["role"] == "assistant"
        match train_on_what:
            case TrainOnWhat.LAST_ASSISTANT_MESSAGE:
                return ctx.is_last and is_assistant
            case TrainOnWhat.LAST_ASSISTANT_TURN:
                return is_assistant and ctx.in_last_assistant_turn
            case TrainOnWhat.ALL_ASSISTANT_MESSAGES:
                return is_assistant
            case TrainOnWhat.ALL_MESSAGES | TrainOnWhat.ALL_TOKENS:
                return True
            case TrainOnWhat.ALL_USER_AND_SYSTEM_MESSAGES:
                return message["role"] in ("user", "system")
            case TrainOnWhat.CUSTOMIZED:
                return message.get("trainable", False)
            case _:
                raise RendererError(f"Unknown train_on_what: {train_on_what}")

    def _last_assistant_turn_start_index(self, messages: list[Message]) -> int:
        """Index of the first message in the turn the model is being asked to produce.

        Everything from here on is the produced turn; everything before it is history. The
        default is the message after the last user one. Renderers whose template draws the
        line elsewhere override this rather than reinterpreting ``ctx.is_last``.
        """
        return max((idx for idx, m in enumerate(messages) if m["role"] == "user"), default=-1) + 1

    def _first_trained_message_index(
        self, messages: list[Message], train_on_what: TrainOnWhat
    ) -> int | None:
        """Index of the message the generation prompt stops before, or None if there isn't one.

        Only the modes that mean "train the turn sampling would produce" have such a point; the
        others weight messages the generation prompt would have rendered as history.

        Deliberately not ``_last_assistant_turn_start_index``: that says where reasoning starts being
        preserved, which a renderer may put earlier than the prompt ends. This says where the
        prompt ends, and it is always the message after the last user one.
        """
        match train_on_what:
            case TrainOnWhat.LAST_ASSISTANT_MESSAGE:
                boundary = len(messages) - 1
            case TrainOnWhat.LAST_ASSISTANT_TURN:
                boundary = (
                    max((idx for idx, m in enumerate(messages) if m["role"] == "user"), default=-1)
                    + 1
                )
            case _:
                return None
        if not 0 <= boundary < len(messages):
            return None
        return boundary if messages[boundary]["role"] == "assistant" else None


def tokens_weights_from_strings_weights(
    strings_weights: list[tuple[str, float]],
    tokenizer: Tokenizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize string segments and build matching per-token weight tensors.

    Each (string, weight) pair is tokenized independently. The first string
    is tokenized with ``add_special_tokens=True``; subsequent strings use
    ``add_special_tokens=False``. Each token inherits the weight of its
    source string.

    Args:
        strings_weights (list[tuple[str, float]]): List of (text, weight)
            pairs. The weight is applied uniformly to all tokens from that
            text segment.
        tokenizer (Tokenizer): The tokenizer to encode strings with.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A ``(tokens, weights)`` tuple where
            ``tokens`` is a 1-D int64 tensor of token IDs and ``weights`` is a
            1-D float tensor of the same length.
    """
    strings, weights = zip(*strings_weights, strict=True)
    token_chunks = [tokenizer.encode(s, add_special_tokens=i == 0) for i, s in enumerate(strings)]
    weights = torch.cat(
        [torch.full((len(chunk),), w) for chunk, w in zip(token_chunks, weights, strict=True)]
    )
    tokens = torch.cat([torch.tensor(chunk) for chunk in token_chunks])
    assert tokens.dtype == torch.int64
    return tokens, weights


def parse_response_for_stop_token(
    response: list[int], tokenizer: Tokenizer, stop_token: int
) -> tuple[Message, ParseTermination]:
    """Parse a sampled token sequence by splitting on a stop token.

    Expects the response to contain exactly zero or one occurrence of the
    stop token. Zero means the model ran out of tokens (returns
    ``MALFORMED``). More than one indicates a sampler bug and raises
    an error.

    Args:
        response (list[int]): Token IDs returned from sampling.
        tokenizer (Tokenizer): The tokenizer used to decode token IDs.
        stop_token (int): The token ID that signals end-of-generation.

    Returns:
        tuple[Message, ParseTermination]: ``STOP_SEQUENCE`` if exactly one stop
            token was found, ``MALFORMED`` if the stop token was missing
            (truncated response). Chat-template renderers using this helper
            don't distinguish EOS from their stop signal — for them the
            chat-end token is both.

    Raises:
        RendererError: If more than one stop token is found in the response.
    """
    emt_count = response.count(stop_token)
    if emt_count == 0:
        str_response = str(tokenizer.decode(response))
        logger.debug(f"Response is not a valid assistant response: {str_response}")
        return Message(role="assistant", content=str_response), ParseTermination.MALFORMED
    elif emt_count == 1:
        str_response = str(tokenizer.decode(response[: response.index(stop_token)]))
        return Message(role="assistant", content=str_response), ParseTermination.STOP_SEQUENCE
    else:
        raise RendererError(
            f"When parsing response, expected to split into 1 or 2 pieces using stop tokens, but got {emt_count}. "
            "You probably are using the wrong stop tokens when sampling"
        )


# Image processing utilities (used by VL renderers)


class ImageProcessorProtocol(Protocol):
    """Protocol for image processors used by vision-language renderers.

    Implementations must provide either ``get_number_of_image_patches`` (used
    by Qwen3-VL style processors) or ``get_resize_config`` (used by Kimi-K2.5
    style processors) to compute the number of image tokens an image will
    produce after preprocessing.

    Attributes:
        merge_size (int): The merge factor for vision tokens (e.g., 2 for
            Qwen3-VL, where patches are merged in 2x2 blocks).
        patch_size (int): The size of each image patch in pixels.
    """

    merge_size: int
    patch_size: int

    def get_number_of_image_patches(
        self, height: int, width: int, images_kwargs: dict | None = None
    ) -> int:
        """Compute the number of raw image patches for the given dimensions.

        Args:
            height (int): Image height in pixels.
            width (int): Image width in pixels.
            images_kwargs (dict | None): Optional processor-specific kwargs.

        Returns:
            int: Number of raw patches before merging. Divide by
                ``merge_size ** 2`` to get the final token count.
        """
        raise NotImplementedError()

    def get_resize_config(self, image_data: dict[str, Any]) -> dict[str, Any]:
        """Compute resize configuration and token count for an image.

        Args:
            image_data (dict[str, Any]): Dict with ``"type": "image"`` and
                an ``"image"`` key containing a PIL Image.

        Returns:
            dict[str, Any]: Configuration dict that must include a
                ``"num_tokens"`` key with the final image token count.
        """
        raise NotImplementedError()


def image_to_chunk(
    image_or_str: Image.Image | str,
    image_processor: ImageProcessorProtocol,
    *,
    encoding: Literal["jpeg", "png"] = "jpeg",
) -> tinker.types.ImageChunk:
    """Convert a PIL Image or image URL to a tinker ImageChunk for vision-language models.

    Handles loading from URLs/data URIs, converting non-RGB modes (RGBA, LA, P)
    to RGB, encoding as JPEG by default or PNG when requested, and computing
    the expected token count via the image processor.

    Args:
        image_or_str (Image.Image | str): A PIL Image object, a URL string,
            or a data URI string pointing to an image.
        image_processor (ImageProcessorProtocol): The image processor used to
            compute the expected number of image tokens.
        encoding: JPEG (default) or PNG. This controls the emitted chunk format,
            not the source file format or model token-count calculation.

    Returns:
        tinker.types.ImageChunk: An ImageChunk containing the encoded
            image bytes and the expected token count.

    Raises:
        RendererError: If ``image_or_str`` is not a PIL Image, URL, or data
            URI, or if the image processor does not support token counting.
    """

    # load an image from a data URI or a URL
    if isinstance(image_or_str, str):
        with urllib.request.urlopen(image_or_str) as response:
            pil_image = Image.open(io.BytesIO(response.read()))

    # Otherwise the image is a PIL image and can be loaded directly
    elif isinstance(image_or_str, Image.Image):
        pil_image = image_or_str

    # Validate the provided data is actually a valid image type
    else:
        raise RendererError("The provided image must be a PIL.Image.Image, URL, or data URI.")

    if encoding not in ("jpeg", "png"):
        raise RendererError(f"Unsupported image chunk encoding: {encoding!r}")

    # Keep the existing JPEG normalization and use RGB for PNG chunks.
    if pil_image.mode in ("RGBA", "LA", "P") or (encoding == "png" and pil_image.mode != "RGB"):
        pil_image = pil_image.convert("RGB")
    if encoding == "png" and "transparency" in pil_image.info:
        pil_image = pil_image.copy()
        pil_image.info.pop("transparency", None)

    img_byte_arr = io.BytesIO()
    pil_image.save(img_byte_arr, format=encoding.upper())
    image_data = img_byte_arr.getvalue()

    # Get the number of expected tokens for the image. The way to do this is not consistent between
    # image processors (qwen3vl supports get_number_of_image_patches, kimi2.5 doesn't but has get_resize_config)
    if hasattr(image_processor, "get_number_of_image_patches"):
        width, height = pil_image.size
        num_image_tokens = (
            image_processor.get_number_of_image_patches(height, width, images_kwargs={})
            // image_processor.merge_size**2
        )
    elif hasattr(image_processor, "get_resize_config"):
        config = image_processor.get_resize_config({"type": "image", "image": pil_image})
        num_image_tokens = config["num_tokens"]
    elif hasattr(image_processor, "_compute_target_patches"):
        # Nemotron 3.5 Super
        processor: Any = image_processor
        pixel_shuffle = processor._downsample_factor**2
        budget = min((processor.max_model_len - 4) * pixel_shuffle, processor.max_num_patches)
        budget = max(budget, processor.min_num_patches)
        w_patches, h_patches = processor._compute_target_patches(pil_image, budget)
        num_image_tokens = w_patches * h_patches // pixel_shuffle
    else:
        raise RendererError(
            f"Don't know how to get the number of image tokens for image processor: {image_processor}"
        )

    return tinker.types.ImageChunk(
        data=image_data,
        format=encoding,
        expected_tokens=num_image_tokens,
    )
