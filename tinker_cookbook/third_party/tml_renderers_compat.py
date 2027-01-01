"""tml-renderers compatibility utilities for tinker-cookbook.

Conversion between tinker-cookbook Messages and ``tml_renderers.chat.MessageList``, built with
the tml-renderers constructors:

- Thinking and text parts keep their order.
- A ``tool_declare`` message keeps its place.
- The conversion drops ``unparsed_tool_calls``: tml-renderers has no content for it.

``tinker_messages_to_sft_message_list`` also sets the training weights that a
``TrainOnWhat`` selects.
"""

from __future__ import annotations

import base64
import io
import json
import wave
from collections.abc import Sequence
from typing import Any, Literal, cast
from urllib.parse import urlparse

from PIL import Image
from tml_renderers import chat as tml_chat

from tinker_cookbook.audio_processing_utils import audio_part_to_input_audio
from tinker_cookbook.image_processing_utils import image_to_data_uri
from tinker_cookbook.messages import (
    AudioPart,
    ContentPart,
    Message,
    ToolCall,
    ToolSpec,
    TrainOnWhat,
)
from tinker_cookbook.third_party.openai_compat import (
    _declared_tools,
    tool_specs_to_openai_tools,
)

_AUDIO_MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac"}


def _tool_declare(message: Message) -> tml_chat.ToolDeclareJson:
    specs = []
    for tool in _declared_tools(message):
        function = tool["function"]
        parameters = function.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("a declared tool's parameters must be a dict")
        type_name, description = tool.get("type"), function.get("description")
        specs.append(
            tml_chat.ToolSpecJson(
                type_name if isinstance(type_name, str) else "function",
                function["name"],
                description if isinstance(description, str) else "",
                parameters,
            )
        )
    return tml_chat.ToolDeclareJson(specs)


def conversation_prefix_with_tools(tools: list[ToolSpec], system_prompt: str = "") -> list[Message]:
    """Declare ``tools`` for the renderer, followed by an optional system prompt.

    The renderer writes the declaration in the model's own format (HF ``tools=``).
    """
    declaration = json.dumps(tool_specs_to_openai_tools(tools))
    prefix: list[Message] = [{"role": "tool_declare", "content": declaration}]
    if system_prompt:
        prefix.append({"role": "system", "content": system_prompt})
    return prefix


def _image(url: str, image_url: dict[str, Any]) -> tml_chat.ImagePointer:
    # tml-renderers reads the size and format of a data URI from its bytes; any other URL
    # must give them.
    formats = {"png": tml_chat.ImageFormat.Png, "jpeg": tml_chat.ImageFormat.Jpeg}
    formats["webp"] = tml_chat.ImageFormat.Webp
    header, _, payload = url.partition(",")
    if url.startswith("data:") and "base64" in header.lower().split(";")[1:]:
        with Image.open(io.BytesIO(base64.b64decode(payload))) as image:
            width, height = image.size
            image_format = formats.get((image.format or "").lower(), tml_chat.ImageFormat.Png)
    elif "width" in image_url and "height" in image_url:
        width, height = image_url["width"], image_url["height"]
        image_format = formats[str(image_url.get("format", "png")).lower()]
    else:
        raise ValueError(f"image {url[:64]!r} must be a base64 data URI or give width and height")
    if width <= 0 or height <= 0:
        raise ValueError(f"image {url[:64]!r} has size {width}x{height}")
    return tml_chat.ImagePointer(url, image_format, width, height)


def _audio(input_audio: dict[str, Any]) -> tml_chat.AudioPointer:
    data, audio_format = input_audio["data"], input_audio["format"].lower()
    if audio_format not in _AUDIO_MIME:
        raise ValueError(f"unsupported audio format {audio_format!r}")
    if audio_format == "wav":
        # tml-renderers reads WAV metadata from the header, not from the part.
        try:
            with wave.open(io.BytesIO(base64.b64decode(data, validate=True)), "rb") as wav:
                num_frames, sample_rate = wav.getnframes(), wav.getframerate()
        except (EOFError, wave.Error) as e:
            raise ValueError(f"could not read WAV header from input_audio data: {e!r}") from e
    elif "num_frames" in input_audio and "sample_rate" in input_audio:
        num_frames, sample_rate = input_audio["num_frames"], input_audio["sample_rate"]
    else:
        raise ValueError(f"{audio_format} input_audio must carry num_frames and sample_rate")
    if sample_rate == 0:
        raise ValueError(f"{audio_format} audio has sample_rate 0")
    formats = {
        "wav": tml_chat.AudioFormat.Wav,
        "mp3": tml_chat.AudioFormat.Mp3,
        "flac": tml_chat.AudioFormat.Flac,
    }
    return tml_chat.AudioPointer(
        f"data:{_AUDIO_MIME[audio_format]};base64,{data}",
        formats[audio_format],
        num_frames,
        sample_rate,
    )


def _is_remote(source: object) -> bool:
    return isinstance(source, str) and urlparse(source).scheme not in ("", "data", "file")


def _remote_audio(part: AudioPart) -> tml_chat.AudioPointer:
    # The renderer decides whether it can load the location; the converter keeps it.
    if "format" not in part or "num_frames" not in part or "sample_rate" not in part:
        raise ValueError("an AudioPart with a URL must give format, num_frames, and sample_rate")
    formats = {
        "wav": tml_chat.AudioFormat.Wav,
        "mp3": tml_chat.AudioFormat.Mp3,
        "flac": tml_chat.AudioFormat.Flac,
    }
    return tml_chat.AudioPointer(
        cast(str, part["audio"]), formats[part["format"]], part["num_frames"], part["sample_rate"]
    )


def _content(part: dict[str, Any]) -> Any:
    match part["type"]:
        case "text":
            return tml_chat.Text(part["text"])
        case "thinking":
            return tml_chat.Thinking(part["thinking"])
        case "image":
            return _image(image_to_data_uri(part["image"], encoding=part.get("encoding")), {})
        case "audio":
            if _is_remote(part["audio"]):
                return _remote_audio(cast(AudioPart, part))
            return _audio(audio_part_to_input_audio(cast(AudioPart, part)))
        case "tool_error":
            return tml_chat.ToolError(part["text"])
        # Accept OpenAI-style parts, as tml_renderers.chat.MessageList.from_oss_messages does.
        case "image_url":
            image_url = part["image_url"]
            if isinstance(image_url, str):
                return _image(image_url, {})
            return _image(image_url["url"], image_url)
        case "input_audio":
            return _audio(part["input_audio"])
    raise ValueError(f"unsupported content part type: {part['type']!r}")


def _invoke_tool(call: ToolCall | dict[str, Any]) -> tml_chat.InvokeTool:
    if not isinstance(call, ToolCall):
        # A dict may omit arguments or give them as an object, as tml-renderers accepts.
        function = dict(call["function"])
        arguments = function.get("arguments")
        function["arguments"] = "{}" if arguments is None else arguments
        if not isinstance(function["arguments"], str):
            function["arguments"] = json.dumps(function["arguments"])
        call = ToolCall.model_validate({**call, "function": function})
    arguments = json.loads(call.function.arguments)
    if not isinstance(arguments, dict):
        raise ValueError("tool call arguments must decode to a JSON object")
    # Each argument value is its own JSON text, in json.dumps's default spacing.
    args = [tml_chat.ToolArg(name, json.dumps(value)) for name, value in arguments.items()]
    return tml_chat.InvokeTool(
        tml_chat.StructuredToolCall(call.function.name, args=args, tool_call_id=call.id)
    )


def _tml_renderers_openai_message(message: Message) -> tml_chat.OpenAIMessage:
    """One tinker-cookbook Message as one ``tml_renderers.chat.OpenAIMessage``."""
    role = message["role"]
    if role == "tool_declare":
        return tml_chat.OpenAIMessage(
            author=tml_chat.Author(tml_chat.AuthorKind.System, "tool_declare"),
            content=[_tool_declare(message)],
        )
    kinds = {
        "user": tml_chat.AuthorKind.User,
        "assistant": tml_chat.AuthorKind.Model,
        "system": tml_chat.AuthorKind.System,
        "tool": tml_chat.AuthorKind.Tool,
    }
    if role not in kinds:
        raise ValueError(f"unsupported role: {role!r}")
    content = message.get("content")
    parts: list[dict[str, Any]] = (
        [{"type": "text", "text": content}]
        if isinstance(content, str)
        else [dict(part) for part in content or []]
    )
    if role != "assistant" and any(part["type"] == "thinking" for part in parts):
        raise ValueError(f"a {role} message has a `thinking` part; only an assistant turn reasons")
    items = [_content(part) for part in parts] or [tml_chat.Text("")]
    calls = [_invoke_tool(call) for call in message.get("tool_calls", [])]
    if calls:
        # A tool-call turn has no empty text part.
        items = [item for item in items if not (isinstance(item, tml_chat.Text) and not item.text)]
    tool_name = message.get("name") if role == "tool" else None
    return tml_chat.OpenAIMessage(
        author=tml_chat.Author(kinds[role], tool_name),
        content=items + calls,
        tool_call_id=message.get("tool_call_id"),
        tool_name=tool_name,
    )


def tinker_messages_to_message_list(messages: Sequence[Message]) -> tml_chat.MessageList:
    """Convert tinker-cookbook Messages to a ``tml_renderers.chat.MessageList``.

    Each Message becomes the Messages of its turn, and an assistant turn ends with
    ``ModelEndSampling``. The Messages of turn ``i`` carry turn id ``i``, so renderers keep two
    adjacent Messages of one role as two turns. The conversion ignores ``trainable``.

    Raises ValueError for an unknown role or content part, a ``thinking`` part outside an
    assistant message, or a ``tool_declare`` message that does not hold a JSON list of OpenAI
    tools.
    """
    return tml_chat.MessageList.from_messages(
        [_tml_renderers_openai_message(message) for message in messages]
    )


def _trained_assistant_indices(messages: Sequence[Message], train_on_what: TrainOnWhat) -> set[int]:
    assistant_indices = {i for i, message in enumerate(messages) if message["role"] == "assistant"}
    match train_on_what:
        case TrainOnWhat.ALL_ASSISTANT_MESSAGES:
            return assistant_indices
        case TrainOnWhat.LAST_ASSISTANT_MESSAGE:
            return {max(assistant_indices)} if assistant_indices else set()
        case TrainOnWhat.LAST_ASSISTANT_TURN:
            # The turn ends at the last assistant message, so a trailing user message does not hide it.
            if not assistant_indices:
                return set()
            last = max(assistant_indices)
            turn_start = (
                max((i for i in range(last) if messages[i]["role"] == "user"), default=-1) + 1
            )
            return {i for i in assistant_indices if i >= turn_start}
        case TrainOnWhat.CUSTOMIZED:
            for i, message in enumerate(messages):
                if message["role"] != "assistant" and message.get("trainable"):
                    raise ValueError(
                        f"message {i} has role {message['role']!r} and trainable=True; "
                        "tml-renderers trains only assistant messages"
                    )
            for i in assistant_indices:
                if "trainable" not in messages[i]:
                    raise ValueError(
                        f"message {i} is an assistant message without trainable; "
                        "CUSTOMIZED needs it on every assistant message"
                    )
            return {i for i in assistant_indices if messages[i].get("trainable")}
        case _:
            raise ValueError(
                f"train_on_what={train_on_what!r} is not supported. Use LAST_ASSISTANT_MESSAGE, "
                "LAST_ASSISTANT_TURN, ALL_ASSISTANT_MESSAGES or CUSTOMIZED."
            )


def tinker_messages_to_sft_message_list(
    messages: Sequence[Message], train_on_what: TrainOnWhat
) -> tml_chat.MessageList:
    """Convert tinker-cookbook Messages to a ``MessageList`` for ``render_for_sft``.

    tml-renderers trains every model Message unless its weight is 0. So each assistant turn
    that ``train_on_what`` does not select gets weight 0 on its model Messages. Under
    ``CUSTOMIZED``, every assistant message must set ``trainable``, and a trainable message of
    another role raises.
    """
    trained = _trained_assistant_indices(messages, train_on_what)
    assistant = {i for i, message in enumerate(messages) if message["role"] == "assistant"}
    untrained = assistant - trained
    zero = tml_chat.TrainingMetadata(0.0, False)
    parts: list[tml_chat.Message] = []
    for part in tinker_messages_to_message_list(messages).messages:
        # The turn id of a part is the index of its Message.
        metadata = part.message_metadata
        product = metadata.product_metadata if metadata is not None else None
        if metadata is None or product is None or product.turn_id is None:
            raise ValueError("tml-renderers set no turn id; tml-renderers>=0.4.2 is required")
        if product.turn_id in untrained:
            part = part.copy(message_metadata=metadata.copy(training_metadata=zero))
        parts.append(part)
    return tml_chat.MessageList(parts)


def _tinker_part(content: Any) -> ContentPart:
    if isinstance(content, tml_chat.Text | tml_chat.ToolError):
        return {"type": "text", "text": content.text}
    if isinstance(content, tml_chat.Thinking):
        return {"type": "thinking", "thinking": content.text}
    if isinstance(content, tml_chat.ImagePointer):
        return {"type": "image", "image": content.location}
    if isinstance(content, tml_chat.AudioPointer):
        formats: dict[Any, Literal["wav", "mp3", "flac"]] = {
            tml_chat.AudioFormat.Wav: "wav",
            tml_chat.AudioFormat.Mp3: "mp3",
            tml_chat.AudioFormat.Flac: "flac",
        }
        audio_format = formats[content.format]
        part: AudioPart = {"type": "audio", "audio": content.location, "format": audio_format}
        # Only an inline WAV gives its frame counts back from its header.
        if audio_format != "wav" or not content.location.startswith("data:"):
            part["num_frames"] = content.num_frames
            part["sample_rate"] = content.sample_rate
        return part
    raise ValueError(f"no tinker-cookbook content part for {type(content).__name__}")


def _tool_call(invoke: tml_chat.InvokeTool) -> ToolCall:
    if invoke.text is not None:
        # tml-renderers' writers refuse a text tool call too: it has no name and arguments.
        raise ValueError("a text tool call has no tinker-cookbook form")
    arguments = {arg.name: json.loads(arg.value) for arg in invoke.args}
    return ToolCall(
        id=invoke.tool_call_id,
        function=ToolCall.FunctionBody(name=invoke.name, arguments=json.dumps(arguments)),
    )


def _tinker_message(turn: tml_chat.OpenAIMessage) -> Message:
    match turn.content:
        case [tml_chat.ToolDeclareJson() as declare]:
            tools = [
                {
                    "type": s.type_name,
                    "function": {
                        "name": s.name,
                        "description": s.description,
                        "parameters": json.loads(s.parameters),
                    },
                }
                for s in declare.tool_specs
            ]
            return Message(role="tool_declare", content=json.dumps(tools, separators=(",", ":")))
    roles = {
        tml_chat.AuthorKind.User: "user",
        tml_chat.AuthorKind.Model: "assistant",
        tml_chat.AuthorKind.System: "system",
        tml_chat.AuthorKind.Tool: "tool",
    }
    calls = [
        _tool_call(cast("tml_chat.InvokeTool", c))
        for c in turn.content
        if isinstance(c, tml_chat.InvokeTool)
    ]
    parts = [_tinker_part(c) for c in turn.content if not isinstance(c, tml_chat.InvokeTool)]
    message = Message(
        role=roles[turn.author.kind],
        content=parts[0]["text"] if len(parts) == 1 and parts[0]["type"] == "text" else parts,
    )
    if calls:
        message["tool_calls"] = calls
    if turn.tool_call_id is not None:
        message["tool_call_id"] = turn.tool_call_id
    if turn.tool_name is not None:
        message["name"] = turn.tool_name
    return message


def message_list_to_tinker_messages(messages: tml_chat.MessageList) -> list[Message]:
    """Convert a ``tml_renderers.chat.MessageList`` to tinker-cookbook Messages.

    ``OpenAIMessage.from_messages`` groups the Messages into turns, and each turn becomes one
    Message. A new turn starts where the turn id changes. Without turn ids, consecutive
    Messages from one author become one Message. The Messages hold
    what tml-renderers stores: images and audio as data URIs, tool parameters with sorted
    keys, and tool-call arguments in ``json.dumps`` form. The conversion does not read
    training weights back.

    Raises ValueError for a text tool call or content with no tinker-cookbook part.
    """
    return [
        _tinker_message(turn) for turn in tml_chat.OpenAIMessage.from_messages(messages.messages)
    ]
