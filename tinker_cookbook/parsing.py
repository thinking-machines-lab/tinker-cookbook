"""Parse sampled replies into cookbook messages, and read replies that do not parse."""

from collections.abc import Sequence
from enum import StrEnum

from tml_renderers import chat
from tml_renderers.parse_errors import (
    ContentParseError,
    EmptyResponseError,
    NonCanonicalMessageError,
    ParseError,
    PartOutOfOrderError,
    UnterminatedContentError,
)
from tml_renderers.renderer import Parser, Renderer

from tinker_cookbook.messages import Message, UnparsedToolCall
from tinker_cookbook.third_party.tml_renderers_compat import (
    message_list_to_tinker_messages,
)


class ParseTermination(StrEnum):
    """How a caller read a sampled reply."""

    STOP_SEQUENCE = "stop_sequence"
    """The model wrote its end token (for example ``<|im_end|>``). The message is the reply."""

    MALFORMED = "malformed"
    """The model did not finish the reply, or the reply cannot be read. The message content is
    the decoded tokens."""

    @property
    def is_stop_sequence(self) -> bool:
        """True when the model wrote its end token."""
        return self == ParseTermination.STOP_SEQUENCE


def _sampled_end(message: chat.Message) -> bool:
    # Kimi, GLM and GPT-OSS parsers close a cut-off reply with an end token that is
    # flagged synthetic. Only an end token the model wrote counts.
    if not isinstance(message.content, chat.ModelEndSampling):
        return False
    metadata = message.message_metadata
    training = metadata.training_metadata if metadata else None
    return not (training and training.is_synthetic)


def parse_reply(parser: Parser, tokens: Sequence[int]) -> Message:
    """Parse a finished reply into a cookbook assistant message.

    ``parser`` is the parser that ``renderer.render_for_completion`` returned with the prompt.
    Raises ``ValueError`` when the reply has no end token or does not parse. Read such a reply
    with ``finished_parts`` or ``decoded_reply``.
    """
    parsed = parser.parse_tokens(tokens)
    if not any(_sampled_end(m) for m in parsed):
        raise ValueError("the reply has no end token that the model wrote")
    [reply] = message_list_to_tinker_messages(chat.MessageList(parsed))
    return reply


def finished_parts(renderer: Renderer, tokens: Sequence[int], error: ValueError) -> Message | None:
    """Return the finished parts of a reply that ends with its end token but does not parse.

    A reply with only its end token gives an empty message. A part out of order keeps the parts
    before it. Other unread content keeps those parts and puts the unread text in
    ``unparsed_tool_calls``. Any other reply gives ``None``.
    """
    end_length = _end_length(renderer, tokens)
    if not end_length:
        return None
    if not isinstance(error, ParseError):
        return None
    kind = error.kind
    if isinstance(kind, EmptyResponseError):
        return {"role": "assistant", "content": ""} if len(tokens) == end_length else None
    if isinstance(kind, UnterminatedContentError):
        return None
    if not isinstance(kind, (ContentParseError, NonCanonicalMessageError)):
        return None
    completed = error.completed
    parts = [message for message, _ in completed]
    reply: Message = {"role": "assistant", "content": ""}
    if parts:
        try:
            [reply] = message_list_to_tinker_messages(chat.MessageList(parts))
        except ValueError:
            return None
    if isinstance(kind, PartOutOfOrderError):
        return reply
    # Each count is the number of tokens of one finished part, in order.
    unread_start = sum(num_tokens for _, num_tokens in completed)
    raw_text = renderer.tokenizer.decode(tokens[unread_start:-end_length]).strip()
    reply["unparsed_tool_calls"] = [UnparsedToolCall(raw_text=raw_text, error=str(kind))]
    return reply


def decoded_reply(renderer: Renderer, tokens: Sequence[int]) -> Message:
    """Return the reply as an assistant message whose content is the decoded tokens."""
    return {"role": "assistant", "content": renderer.tokenizer.decode(tokens)}


def with_end_token(renderer: Renderer, tokens: Sequence[int]) -> list[int]:
    """Return ``tokens`` ending with the renderer's end token.

    Use it when a stop that the caller set ended the reply: ``parse_reply`` reads a reply as
    finished only when it ends with the end token.
    """
    reply = list(tokens)
    stop = renderer.stop()
    if isinstance(stop, str):
        end = renderer.tokenizer.encode_ordinary(stop)
        return reply if reply[-len(end) :] == end else reply + end
    if not (isinstance(stop, list) and stop and isinstance(stop[0], int)):
        raise ValueError(f"renderer stop {stop!r} has no end token")
    return reply if reply and reply[-1] in stop else [*reply, stop[0]]


def _end_length(renderer: Renderer, tokens: Sequence[int]) -> int:
    """The number of trailing tokens that are the renderer's end, or 0."""
    stop = renderer.stop()
    if isinstance(stop, str):
        end = renderer.tokenizer.encode_ordinary(stop)
        return len(end) if list(tokens[-len(end) :]) == end else 0
    return 1 if tokens and isinstance(stop, list) and tokens[-1] in stop else 0
