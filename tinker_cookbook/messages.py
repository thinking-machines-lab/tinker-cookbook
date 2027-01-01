"""Conversation types: messages, content parts, tool calls, tool specs and TrainOnWhat."""

from enum import StrEnum
from typing import Any, Literal, NotRequired, TypedDict

import pydantic
from PIL import Image

from tinker_cookbook.exceptions import RendererError


class StrictBase(pydantic.BaseModel):
    """
    Pydantic base class that's immutable and doesn't silently ignore extra fields.
    """

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    def __str__(self) -> str:
        return repr(self)


class ToolCall(StrictBase):
    """
    Structured tool invocation following OpenAI/kosong format.

    This represents a request to invoke a tool/function. The structure follows
    the OpenAI function calling format for compatibility with various LLM APIs.

    Example:
        tool_call = ToolCall(
            function=ToolCall.FunctionBody(
                name="search",
                arguments='{"query_list": ["python async", "pydantic validation"]}'
            ),
            id="call_abc123"
        )
    """

    class FunctionBody(pydantic.BaseModel):
        """
        Tool call function body containing the tool name and arguments.

        The arguments field must be a valid JSON string that will be parsed
        by the tool implementation.
        """

        name: str
        """The name of the tool to be called."""
        arguments: str
        """Arguments of the tool call in JSON string format."""

    type: Literal["function"] = "function"
    """Tool call type, must be 'function' for compatibility."""

    id: str | None = None
    """Optional unique identifier for tracking this specific tool call."""

    function: FunctionBody
    """The function body containing tool name and arguments."""


class UnparsedToolCall(StrictBase):
    """
    Represents a tool call that failed to parse from model output.

    When a model generates text that looks like a tool call but cannot be
    parsed (e.g., invalid JSON), this class captures the raw text and error
    for debugging and optional re-rendering.

    Example:
        unparsed = UnparsedToolCall(
            raw_text='<tool_call>{"name": "search", invalid json}</tool_call>',
            error="Invalid JSON: Expecting property name"
        )
    """

    raw_text: str
    """The original text from the model that failed to parse."""

    error: str
    """Description of what went wrong during parsing."""


class TextPart(TypedDict):
    """A chunk of text content in a message, usually meant to be visible to the user
    (unlike ThinkingPart, which is internal reasoning)."""

    type: Literal["text"]
    text: str


class ImagePart(TypedDict):
    """A chunk of image content in a message.

    The image is a ``PIL.Image.Image``, a local path, a ``file://`` URI, or a ``data:`` URI.
    A remote URL (``http(s)``, ``gs``, ``s3``, ...) raises ``ValueError`` when the message
    is rendered.

    Attributes:
        type: Must be ``"image"``.
        image: The image, as a ``PIL.Image.Image`` or a path or URI string.
        encoding: Optional output encoding for local image data. The default follows
            the renderer's existing behavior. PNG avoids lossy RGB re-encoding.
            OpenAI-compatible adapters require local or inline data for explicit encoding.
    """

    type: Literal["image"]
    image: str | Image.Image
    encoding: NotRequired[Literal["jpeg", "png"]]


class AudioPart(TypedDict):
    """A chunk of input audio in a message.

    ``audio`` accepts encoded bytes, a base64 ``data:`` URI, or a local path; these are
    loaded into memory as base64-encoded audio. A remote URL is passed to the renderer as
    is, and must give ``format``, ``num_frames`` and ``sample_rate``.

    WAV metadata is read from the file header. MP3 and FLAC inputs must also
    provide ``num_frames`` and ``sample_rate`` because the OpenAI-compatible
    parser cannot derive that metadata without decoding them.
    """

    type: Literal["audio"]
    audio: str | bytes
    format: NotRequired[Literal["wav", "mp3", "flac"]]
    num_frames: NotRequired[int]
    sample_rate: NotRequired[int]


class ThinkingPart(TypedDict):
    """Model's internal reasoning (chain-of-thought) as a content part."""

    type: Literal["thinking"]
    thinking: str  # The thinking/reasoning content


ContentPart = TextPart | ImagePart | AudioPart | ThinkingPart


Role = str


Content = str | list[ContentPart]


class Message(TypedDict):
    """
    Container for a single turn in a multi-turn conversation.

    Args:

    role: Role
        String that denotes the source of the message, typically system, user, assistant, and tool.
    content: Content
        Content of the message, can be a string, or a list of ContentPart.
        When content is a list, it can contain TextPart, ImagePart, and ThinkingPart elements.
        ThinkingPart represents the model's internal reasoning (chain-of-thought).
    tool_calls: NotRequired[list[ToolCall]]
        Optional sequence of successfully parsed tool calls generated by the model.
    unparsed_tool_calls: NotRequired[list[UnparsedToolCall]]
        Optional sequence of tool calls that failed to parse (e.g., invalid JSON).
        The raw text is preserved for debugging or re-rendering.
    trainable: NotRequired[bool]
        Optional indicator whether this message should contribute to the training loss.
    tool_call_id: NotRequired[str]
        For tool result messages (role="tool"): ID correlating this result to a specific
        tool call. Used by renderers whose wire format references calls by ID (e.g., Kimi K2
        renders "## Return of {tool_call_id}"). The value should match ToolCall.id from the
        assistant's tool_calls. Not all formats use IDs - GptOss/Harmony does not.
    name: NotRequired[str]
        For tool result messages (role="tool"): The function name that was called.
        Required by GptOss (renders "<|start|>functions.{name}..."), optional for others.
        When constructing tool results, include both name and tool_call_id when available
        since different renderers require different fields.

    """

    role: Role
    content: Content

    tool_calls: NotRequired[list[ToolCall]]
    unparsed_tool_calls: NotRequired[list["UnparsedToolCall"]]
    trainable: NotRequired[bool]
    tool_call_id: NotRequired[str]
    name: NotRequired[str]


class ToolSpec(TypedDict):
    """
    Tool specification following the OpenAI function calling format.

    This represents a tool that can be called by the model, including its name,
    description, and parameter schema.

    Example:
        tool_spec: ToolSpec = {
            "name": "get_weather",
            "description": "Get the current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"},
                },
                "required": ["location"],
            },
        }
    """

    name: str
    """The name of the tool."""
    description: str
    """A description of what the tool does."""
    parameters: dict
    """JSON Schema object describing the tool's parameters."""


def ensure_text(content: Content) -> str:
    """Assert that content is text-only and return it as a string.

    Use this to validate that message content is text-only before
    processing it in code paths that don't support multimodal content.

    Args:
        content (Content): Message content, either a string or a list of
            ContentPart elements.

    Returns:
        str: The text content as a plain string.

    Raises:
        RendererError: If content contains images, multiple parts, or is
            otherwise not pure text.

    Example::

        msg: Message = {"role": "user", "content": "Hello"}
        text = ensure_text(msg["content"])  # "Hello"
    """
    if isinstance(content, str):
        return content
    if len(content) == 1 and content[0]["type"] == "text":
        return content[0]["text"]
    raise RendererError(f"Expected text content, got multimodal content with {len(content)} parts")


def ensure_list(content: Content) -> list[ContentPart]:
    """Normalize content to list form. Wraps string content in a TextPart.

    Args:
        content (Content): Message content, either a string or a list of
            ContentPart elements.

    Returns:
        list[ContentPart]: The content as a list of ContentPart elements.
            If the input is a string, it is wrapped in a single TextPart.
    """
    if isinstance(content, str):
        return [TextPart(type="text", text=content)]
    return content


def content_to_jsonable(content: Content) -> str | list[dict[str, Any]]:
    """Convert message content to a JSON-serializable structure.

    Transforms ContentPart lists into plain dicts suitable for ``json.dumps``.
    String content is returned as-is. PIL Image objects in ImagePart are
    dropped (only URL strings are preserved).

    Args:
        content (Content): Message content, either a string or a list of
            ContentPart elements.

    Returns:
        str | list[dict[str, Any]]: The content in a JSON-serializable form.
            Returns the original string if content is a string, otherwise a
            list of dicts with ``type`` keys.

    Raises:
        RendererError: If an unknown content part type is encountered.
    """
    if isinstance(content, str):
        return content

    result: list[dict[str, Any]] = []
    for part in content:
        if part["type"] == "text":
            result.append({"type": "text", "text": part["text"]})
        elif part["type"] == "thinking":
            result.append({"type": "thinking", "thinking": part["thinking"]})
        elif part["type"] == "image":
            image: str | Image.Image = part["image"]
            image_part: dict[str, Any] = {"type": "image"}
            if isinstance(image, str):
                image_part["image"] = image
            if "encoding" in part:
                image_part["encoding"] = part["encoding"]
            result.append(image_part)
        else:
            raise RendererError(f"Unknown content part type: {part['type']}")
    return result


def message_to_jsonable(message: Message) -> dict[str, Any]:
    """Convert a Message TypedDict to a JSON-serializable dict without losing metadata.

    Preserves all optional fields (tool_calls, unparsed_tool_calls, trainable,
    tool_call_id, name) when present. ToolCall and UnparsedToolCall objects are
    serialized via their ``model_dump`` method.

    Args:
        message (Message): The message to convert.

    Returns:
        dict[str, Any]: A JSON-serializable dict representation of the message.
    """
    result: dict[str, Any] = {
        "role": message["role"],
        "content": content_to_jsonable(message["content"]),
    }
    if "tool_calls" in message:
        result["tool_calls"] = [tc.model_dump(mode="json") for tc in message["tool_calls"]]
    if "unparsed_tool_calls" in message:
        result["unparsed_tool_calls"] = [
            tc.model_dump(mode="json") for tc in message["unparsed_tool_calls"]
        ]
    if "trainable" in message:
        result["trainable"] = message["trainable"]
    if "tool_call_id" in message:
        result["tool_call_id"] = message["tool_call_id"]
    if "name" in message:
        result["name"] = message["name"]
    return result


def get_text_content(message: Message) -> str:
    """Extract text content from message, stripping thinking parts.

    Use this after parse_reply when you only need the text output,
    ignoring any thinking/reasoning content.

    Args:
        message (Message): The message to extract text from.

    Returns:
        str: Concatenated text from all TextPart elements. If the message
            content is a plain string, it is returned as-is.

    Example::

        msg = parse_reply(parser, tokens)
        answer = get_text_content(msg)  # text only, no <think> blocks
    """
    content = message["content"]
    if isinstance(content, str):
        return content
    return "".join(p["text"] for p in content if p["type"] == "text")


def format_content_as_string(content: Content, separator: str = "\n") -> str:
    """Format message content as a string, handling all content part types.

    Unlike get_text_content which only extracts text parts, this formats
    all content parts as a readable string. Images are wrapped as
    ``<image>url</image>`` for URL strings or
    ``<image>Image(WxH, mode)</image>`` for PIL objects. Raises
    ``RendererError`` for unknown part types.

    This is useful for logging and for compatibility with APIs that expect
    string content (e.g., OpenAI Chat Completions API), but we don't
    recommend it if you need to ensure correctness - prefer working with
    structured content directly and using render_for_completion to convert
    to tokens.

    Args:
        content (Content): Message content (string or list of ContentPart).
        separator (str): String to join parts with. Default is newline.

    Returns:
        str: Formatted string representation of all content parts.

    Raises:
        RendererError: If an unknown content part type is encountered.
    """
    if isinstance(content, str):
        return content

    parts = []
    for p in content:
        if p["type"] == "thinking":
            parts.append(f"<think>{p['thinking']}</think>")
        elif p["type"] == "text":
            parts.append(p["text"])
        elif p["type"] == "image":
            img = p["image"]
            if isinstance(img, str):
                parts.append(f"<image>{img}</image>")
            else:
                parts.append(f"<image>Image({img.size[0]}x{img.size[1]}, {img.mode})</image>")
        else:
            raise RendererError(f"Unknown content part type: {p['type']}")
    return separator.join(parts)


class TrainOnWhat(StrEnum):
    """Which assistant messages a supervised example trains on.

    Only assistant messages are trained. System, user and tool messages are context.

    Members:
        LAST_ASSISTANT_MESSAGE: Train only on the final assistant message.
        LAST_ASSISTANT_TURN: Train on the assistant messages after the last user message.
            Tool results between them are not trained.
        ALL_ASSISTANT_MESSAGES: Train on every assistant message in the conversation.
        CUSTOMIZED: Every assistant message must set ``trainable``; ``True`` trains it.
            A missing ``trainable``, or ``trainable=True`` on a non-assistant message, raises
            ``ValueError``.
    """

    LAST_ASSISTANT_MESSAGE = "last_assistant_message"
    LAST_ASSISTANT_TURN = "last_assistant_turn"
    ALL_ASSISTANT_MESSAGES = "all_assistant_messages"
    CUSTOMIZED = "customized"
