"""
Qwen3 family renderers - text and vision-language models.

Includes:
- Qwen3Renderer: Base Qwen3 with thinking enabled
- Qwen3DisableThinkingRenderer: Qwen3 with thinking disabled
- Qwen3InstructRenderer: Qwen3 instruct 2507 models (no <think> tag)
- Qwen3VLRenderer: Vision-language Qwen3 with thinking
- Qwen3VLInstructRenderer: Vision-language instruct models
"""

import copy
import json
import re
from typing import cast

import tinker
from tokenizers import Tokenizer as BackendTokenizer

from tinker_cookbook.exceptions import RendererError
from tinker_cookbook.image_processing_utils import ImageProcessor
from tinker_cookbook.renderers.base import (
    ContentPart,
    ImagePart,
    ImageProcessorProtocol,
    Message,
    ParseTermination,
    RenderContext,
    RenderedMessage,
    Renderer,
    TextPart,
    ToolCall,
    ToolSpec,
    UnparsedToolCall,
    _tool_call_payload,
    detect_unterminated_tool_block,
    has_thinking,
    image_to_chunk,
    parse_content_blocks,
    parse_response_for_stop_token,
    remove_thinking,
)
from tinker_cookbook.tokenizer_utils import Tokenizer


def _frame_thinking(reasoning: str) -> str:
    """Frame reasoning the way Qwen3's chat template does.

    The template writes `<think>\\n{reasoning}\\n</think>\\n\\n` around the turn being
    produced -- padded, and present even when the reasoning is empty. Rendering
    `<think>{reasoning}</think>` instead differs from `apply_chat_template` by 3 tokens
    with reasoning and 4 without, on the turn the model is about to continue.
    """
    return "<think>\n" + reasoning.strip("\n") + "\n</think>\n\n"


def _unframe_thinking(parts: list[ContentPart]) -> list[ContentPart]:
    """Reverse `_frame_thinking`, so render -> parse is the identity.

    The template's `strip`/`lstrip` mean the padding is framing rather than content, and
    an empty block is a turn that did not reason rather than one that reasoned emptily.
    """
    out: list[ContentPart] = []
    after_block = False
    for p in parts:
        if p["type"] == "thinking":
            reasoning = p["thinking"].strip("\n")
            if reasoning:
                out.append({"type": "thinking", "thinking": reasoning})
            # An empty block is dropped, but the content after it was still lstripped.
            after_block = True
        elif p["type"] == "text":
            out.append(
                {"type": "text", "text": p["text"].lstrip("\n") if after_block else p["text"]}
            )
            after_block = False
        else:
            out.append(p)
            after_block = False
    return out


_CONTENT_BLOCK_RE = re.compile(r"<think>.*?</think>|<tool_call>.*?</tool_call>", re.DOTALL)


def _unframe_tool_call_separators(content: str, *, frames_thinking: bool) -> str:
    """Strip the single separator newline render_message writes before and between tool calls.

    Reverses the leading newline emitted before the first <tool_call> when text precedes it and
    the newline joining consecutive <tool_call> blocks so parse_response -> render_message
    round-trips identically.
    """
    if "<tool_call>" not in content:
        return content
    out: list[str] = []
    pos = 0
    prev_kind: str | None = None
    for match in _CONTENT_BLOCK_RE.finditer(content):
        gap = content[pos : match.start()]
        is_tool_call = match.group(0).startswith("<tool_call>")
        if is_tool_call:
            if prev_kind == "tool_call":
                if gap == "\n":
                    gap = ""
            elif prev_kind == "think" and frames_thinking:
                if gap.lstrip("\n") and gap.endswith("\n"):
                    gap = gap[:-1]
            elif gap.endswith("\n") and len(gap) > 1:
                gap = gap[:-1]
        out.append(gap)
        out.append(match.group(0))
        pos = match.end()
        prev_kind = "tool_call" if is_tool_call else "think"
    out.append(content[pos:])
    return "".join(out)


def _merge_consecutive_text_parts(
    chunks: list[ImagePart | TextPart],
) -> list[ImagePart | TextPart]:
    """Merge consecutive TextParts into single parts.

    This ensures text is tokenized as a single string, matching HuggingFace's
    apply_chat_template behavior which tokenizes the full rendered string at once.
    Without merging, tokenization boundaries between chunks can produce different
    token sequences (though they decode to identical strings).
    """
    if not chunks:
        return chunks

    merged: list[ImagePart | TextPart] = [chunks[0]]
    for chunk in chunks[1:]:
        if chunk["type"] == "text" and merged[-1]["type"] == "text":
            merged[-1] = TextPart(type="text", text=merged[-1]["text"] + chunk["text"])
        else:
            merged.append(chunk)
    return merged


def _content_tokenizer(tokenizer: Tokenizer) -> BackendTokenizer:
    """A private backend tokenizer that encodes special-token text in content literally.

    Asking the shared HF tokenizer to split special tokens writes its
    backend's ``encode_special_tokens`` flag whenever the requested value differs
    and never restores it, so concurrent encodes from several threads race on
    that write ("RuntimeError: Already borrowed"). This copy is configured once
    and afterwards only read, as is the shared tokenizer.
    """
    content = cast(BackendTokenizer, copy.deepcopy(tokenizer.backend_tokenizer))
    content.encode_special_tokens = True
    return content


class Qwen3Renderer(Renderer):
    """
    Renderer for Qwen3 models with thinking enabled.

    This renderer is designed to match HuggingFace's Qwen3 chat template behavior
    (with enable_thinking=True, which is the default). This ensures compatibility
    with the OpenAI-compatible /chat/completions endpoint, which uses HF templates.

    Reference: https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json

    Format:
        <|im_start|>system
        You are Qwen, created by Alibaba Cloud.<|im_end|>
        <|im_start|>user
        What can you help me with?<|im_end|>
        <|im_start|>assistant
        <think>
        [reasoning content]
        </think>
        I can help you with...<|im_end|>

    The default strip_thinking_from_history=True matches HF behavior where thinking
    blocks are stripped from historical assistant messages in multi-turn conversations.
    Use strip_thinking_from_history=False for multi-turn RL to get the extension property.
    """

    supports_streaming = True
    # The 2507-Instruct variants below do not use the `<think>` tag at all, so they must
    # not be given the block the template writes around a produced turn.
    frames_thinking = True

    def _frames_produced_turn(self, message: Message, ctx: RenderContext) -> bool:
        """Whether to frame this message the way the template frames a produced turn.

        `chat_template` gates on `loop.index0 > ns.last_query_index`, so only a turn after
        the last user message is framed. That rule is positional, and the extension
        property needs an assistant turn to render the same wherever it sits -- so when
        history keeps its thinking (`strip_thinking_from_history=False`, the configuration
        that claims the property) every assistant turn is framed alike instead. The
        default configuration strips history, where the positional rule is exact.
        """
        if not self.frames_thinking or message["role"] != "assistant":
            return False
        if ctx.last_user_index < 0:
            # The template gates on `loop.index0 > ns.last_query_index`, and that defaults to
            # the final index when no user message exists -- so a conversation without one is
            # never framed, however it ends.
            return False
        return ctx.is_last or not self.strip_thinking_from_history

    def __init__(self, tokenizer: Tokenizer, strip_thinking_from_history: bool = True):
        """
        Args:
            tokenizer: The tokenizer to use for encoding.
            strip_thinking_from_history: When True (default), strips <think>...</think> blocks
                from assistant messages in multi-turn history. This matches HuggingFace's
                Qwen3 chat template behavior. Set to False to preserve thinking in history
                (useful for multi-turn RL where you need the extension property).

        Note: When strip_thinking_from_history=True, this renderer produces identical
        tokens to HuggingFace's apply_chat_template with enable_thinking=True.

        See /rl/sequence-extension in the docs for details on how strip_thinking_from_history
        affects multi-turn RL compute efficiency.
        """
        super().__init__(tokenizer)
        self.strip_thinking_from_history = strip_thinking_from_history
        self._content_tokenizer = _content_tokenizer(tokenizer)

    @property
    def has_extension_property(self) -> bool:
        """Extension property depends on strip_thinking_from_history setting.

        When strip_thinking_from_history=False, thinking blocks are preserved in
        history, so each successive observation is a prefix extension of the previous.

        When strip_thinking_from_history=True (default), thinking blocks are stripped
        from historical messages, breaking the extension property.
        """
        return not self.strip_thinking_from_history

    def _get_qwen_role_for_message(self, message: Message) -> str:
        """Get the role to use for rendering a message in Qwen format.

        Per HuggingFace Qwen3 chat template, tool messages are rendered with role "user".
        """
        role = message["role"]
        if role == "tool":
            return "user"
        return role

    def _wrap_qwen_tool_response(self, content: str) -> str:
        """Wrap tool response content in Qwen's <tool_response> tags."""
        return f"<tool_response>\n{content}\n</tool_response>"

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        """Render a chat message into Qwen3 ``<|im_start|>``/``<|im_end|>`` token chunks.

        Handles structured content (ThinkingPart, TextPart), tool call formatting,
        and optional stripping of thinking blocks from historical assistant messages.

        Args:
            message (Message): The chat message to render.
            ctx (RenderContext): Positional context including index and is_last flag.

        Returns:
            RenderedMessage: Header and output token chunks for the message.
        """
        maybe_newline = "\n" if ctx.idx > 0 else ""

        role = self._get_qwen_role_for_message(message)
        header_str = f"{maybe_newline}<|im_start|>{role}\n"

        content = message["content"]
        frames = self._frames_produced_turn(message, ctx)
        has_reasoning = has_thinking(content)

        if isinstance(content, list):
            # Structured content - handle with list operations
            parts = content
            if (
                self.strip_thinking_from_history
                and message["role"] == "assistant"
                and not ctx.is_last
            ):
                # Remove thinking parts for historical messages
                parts = remove_thinking(parts)
            # Render parts in order, preserving interleaved thinking/text structure.
            # No separator needed - whitespace is preserved in TextPart for roundtrip identity.
            rendered_parts = []
            has_text = False
            after_block = False
            for p in parts:
                if p["type"] == "thinking":
                    rendered_parts.append(
                        _frame_thinking(p["thinking"])
                        if frames
                        else f"<think>{p['thinking']}</think>"
                    )
                    after_block = frames
                elif p["type"] == "text":
                    # `content.lstrip('\n')` from template line 44: the block has just
                    # written the padding, so content must not add its own.
                    text = p["text"].lstrip("\n") if after_block else p["text"]
                    rendered_parts.append(text)
                    if text:
                        has_text = True
                    after_block = False
            output_content = "".join(rendered_parts)
        elif frames and "</think>" in content:
            # An inline block in string content is normalized the way the template
            # normalizes it, so `<think>\n\n</think>\nx` and `<think>\n\n</think>\n\nx`
            # both render as the latter rather than passing through as written.
            reasoning, _, rest = content.partition("</think>")
            text = rest.lstrip("\n")
            output_content = _frame_thinking(reasoning.rpartition("<think>")[2]) + text
            has_text = bool(text)
        else:
            # String content - pass through as-is.
            # Note: strip_thinking_from_history only works with list-based content.
            # For stripping to work on historical messages, use structured content
            # with ThinkingPart separated from text (as returned by parse_response).
            output_content = content
            # The template's `content` is the message's own text, not the framing think block.
            has_text = bool(output_content)

        # The template opens the block on the turn being produced whether or not it
        # reasoned, so a turn that did not reason still gets an empty one -- whatever
        # shape its content arrived in.
        if frames and not has_reasoning:
            output_content = _frame_thinking("") + output_content.lstrip("\n")

        # Handle tool response wrapping
        if message["role"] == "tool":
            output_content = self._wrap_qwen_tool_response(output_content)

        # Handle tool_calls field
        if "tool_calls" in message:
            # The template separates the calls from the text before them, and from each
            # other, but writes nothing before the first when there is no text:
            # `{%- if (loop.first and content) or (not loop.first) %}{{- \'\\n\' }}`.
            calls = "\n".join(
                [
                    f"<tool_call>\n{json.dumps(_tool_call_payload(tool_call))}\n</tool_call>"
                    for tool_call in message["tool_calls"]
                ]
            )
            output_content += ("\n" if has_text else "") + calls
        header = tinker.types.EncodedTextChunk(
            tokens=self.tokenizer.encode(header_str, add_special_tokens=False)
        )
        output: list[tinker.ModelInputChunk] = [
            tinker.types.EncodedTextChunk(
                tokens=self._content_tokenizer.encode(output_content, add_special_tokens=False).ids
            ),
            tinker.types.EncodedTextChunk(tokens=[self._end_message_token]),
        ]
        return RenderedMessage(header=header, output=output)

    @property
    def _end_message_token(self) -> int:
        tokens = self.tokenizer.encode("<|im_end|>", add_special_tokens=False)
        assert len(tokens) == 1, f"Expected single token for <|im_end|>, got {len(tokens)}"
        return tokens[0]

    def get_stop_sequences(self) -> list[int]:
        """Return stop sequences for Qwen3 generation.

        Returns:
            list[int]: Single-element list containing the ``<|im_end|>`` token ID.
        """
        return [self._end_message_token]

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        """Parse sampled token IDs back into an assistant Message.

        Decodes the response, strips the ``<|im_end|>`` stop token, and parses
        ``<think>...</think>`` blocks into ThinkingPart and ``<tool_call>...</tool_call>``
        blocks into ToolCall objects.

        Args:
            response (list[int]): Raw token IDs from the sampler.

        Returns:
            tuple[Message, ParseTermination]: ``STOP_SEQUENCE`` if the
                ``<|im_end|>`` stop token was found, ``MALFORMED`` otherwise.
        """
        response = self._normalize_response_tokens(response)
        assistant_message, termination = parse_response_for_stop_token(
            response, self.tokenizer, self._end_message_token
        )
        if not termination.is_clean:
            return assistant_message, termination

        # Parse <think>...</think> and <tool_call>...</tool_call> blocks together
        # to preserve ordering. Tool calls use Qwen's format:
        # - https://qwen.readthedocs.io/en/latest/getting_started/concepts.html#tool-calling
        # - https://github.com/QwenLM/Qwen-Agent/blob/main/qwen_agent/llm/fncall_prompts/nous_fncall_prompt.py#L279-L282
        assert isinstance(assistant_message["content"], str)
        content = assistant_message["content"]

        # Parse all blocks in one pass, preserving order
        result = parse_content_blocks(
            _unframe_tool_call_separators(content, frames_thinking=self.frames_thinking)
        )

        if result is not None:
            parts, tool_results = result
            assistant_message["content"] = (
                _unframe_thinking(parts) if self.frames_thinking else parts
            )

            tool_calls = [t for t in tool_results if isinstance(t, ToolCall)]
            unparsed = [t for t in tool_results if isinstance(t, UnparsedToolCall)]
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            if unparsed:
                assistant_message["unparsed_tool_calls"] = unparsed
        else:
            # No special blocks found - keep as string for backward compatibility
            assistant_message["content"] = content

        self._append_unterminated_tool_block(assistant_message, content)
        return assistant_message, termination

    @staticmethod
    def _append_unterminated_tool_block(message: Message, content: str) -> None:
        """Surface a ``<tool_call>`` block that was opened but never closed.

        Such a response can still terminate cleanly on ``<|im_end|>``;
        without this check the dangling block degrades silently to plain
        text. Detected blocks are appended to ``unparsed_tool_calls`` so the
        failure is recoverable (a content-level parse failure).
        """
        dangling = detect_unterminated_tool_block(content, "<tool_call>", "</tool_call>")
        if dangling is not None:
            message["unparsed_tool_calls"] = [
                *message.get("unparsed_tool_calls", []),
                dangling,
            ]

    def _parse_response_for_streaming(
        self, response: list[int]
    ) -> tuple[Message, ParseTermination]:
        """Parse response for streaming, always applying full content parsing.

        Unlike parse_response which short-circuits on missing stop token,
        this always parses think blocks and tool calls from the content.
        This ensures the final Message emitted by streaming is complete
        even for truncated responses.

        Note: _normalize_response_tokens is NOT called here because
        parse_response_streaming already normalizes before feeding tokens
        to the parser.
        """
        assistant_message, termination = parse_response_for_stop_token(
            response, self.tokenizer, self._end_message_token
        )

        assert isinstance(assistant_message["content"], str)
        content = assistant_message["content"]

        result = parse_content_blocks(
            _unframe_tool_call_separators(content, frames_thinking=self.frames_thinking)
        )

        if result is not None:
            parts, tool_results = result
            assistant_message["content"] = (
                _unframe_thinking(parts) if self.frames_thinking else parts
            )

            tool_calls = [t for t in tool_results if isinstance(t, ToolCall)]
            unparsed = [t for t in tool_results if isinstance(t, UnparsedToolCall)]
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            if unparsed:
                assistant_message["unparsed_tool_calls"] = unparsed
        else:
            assistant_message["content"] = content

        self._append_unterminated_tool_block(assistant_message, content)
        return assistant_message, termination

    def to_openai_message(self, message: Message) -> dict:
        """Convert a Message to OpenAI API format with reasoning_content for thinking.

        Qwen3's HF template accepts either:
        - message['reasoning_content'] as a separate field
        - <think>...</think> embedded in content

        We use reasoning_content for cleaner separation.
        """
        result: dict = {"role": message["role"]}

        content = message["content"]
        if isinstance(content, str):
            result["content"] = content
        else:
            # Extract thinking into reasoning_content, keep text in content
            thinking_parts = []
            text_parts = []
            for p in content:
                if p["type"] == "thinking":
                    thinking_parts.append(p["thinking"])
                elif p["type"] == "text":
                    text_parts.append(p["text"])
                # Skip tool_call/unparsed_tool_call - handled via tool_calls field

            result["content"] = "".join(text_parts)
            if thinking_parts:
                result["reasoning_content"] = "".join(thinking_parts)

        # Handle tool_calls
        if "tool_calls" in message and message["tool_calls"]:  # noqa: RUF019
            result["tool_calls"] = [
                {
                    "type": "function",
                    "id": tc.id,
                    "function": {
                        "name": tc.function.name,
                        "arguments": self._to_openai_tool_arguments(tc.function.arguments),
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

    def _to_openai_tool_arguments(self, arguments: str) -> str | dict:
        """Convert tool arguments for OpenAI-compatible message payloads.

        Qwen3 templates accept JSON-string arguments directly; subclasses can
        override to return dicts for templates that iterate over arguments.
        """
        return arguments

    def create_conversation_prefix_with_tools(
        self, tools: list[ToolSpec], system_prompt: str = ""
    ) -> list[Message]:
        """Create system message with Qwen3 tool specifications.

        Qwen3 uses XML `<tools>` tags containing JSON tool definitions in OpenAI format,
        appended to the system message content.

        References:
        - https://qwen.readthedocs.io/en/latest/getting_started/concepts.html#tool-calling
        - https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json
        """
        tools_text = ""
        if tools:
            # Each tool is wrapped in {"type": "function", "function": {...}} per OpenAI format
            # Use separators=(", ", ": ") to match HF's tojson filter output
            tool_lines = "\n".join(
                json.dumps(
                    {"type": "function", "function": tool},
                    separators=(", ", ": "),
                )
                for tool in tools
            )
            tools_text = f"""# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_lines}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""

        # Add separator between system prompt and tools if system prompt exists
        if system_prompt:
            content = system_prompt + "\n\n" + tools_text
        else:
            content = tools_text

        return [Message(role="system", content=content)]


class Qwen3DisableThinkingRenderer(Qwen3Renderer):
    """
    Renderer for Qwen3 hybrid models with thinking disabled.

    This renderer matches HuggingFace's Qwen3 chat template behavior with
    enable_thinking=False (or thinking=False for apply_chat_template). It adds
    empty <think>\\n\\n</think>\\n\\n blocks to assistant messages, signaling to
    the model that it should respond directly without extended reasoning.

    Use this renderer when you want to train or sample from Qwen3 models in
    "non-thinking" mode while maintaining compatibility with the OpenAI endpoint.
    """

    disables_thinking = True

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        """Refuse a produced turn in a conversation with no user message.

        The template gates the empty block on `loop.index0 > ns.last_query_index`, and with
        no user message `last_query_index` is the final index -- so nothing is ever after it
        and the document carries no block. `add_generation_prompt` writes one regardless. The
        two cannot both be honoured: the turn would train after a prompt that always opens a
        block the training sequence does not contain.
        """
        if (
            message["role"] == "assistant"
            and ctx.is_last
            and message.get("content")
            and ctx.last_user_index < 0
        ):
            raise RendererError(
                "this conversation has no user message, so Qwen3's template writes no empty "
                "think block on the produced turn -- but the generation prompt always opens "
                "one. Add a user message, or render with thinking enabled."
            )
        return super().render_message(message, ctx)

    def _get_generation_suffix(self, role: str, ctx: RenderContext) -> list[int]:
        """The empty block is part of the prompt, so sampling starts after it.

        The Qwen3.5 disable-thinking renderer says the same thing the same way.
        """
        maybe_newline = "\n" if ctx.idx > 0 else ""
        return self.tokenizer.encode(
            f"{maybe_newline}<|im_start|>{role}\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )


class Qwen3InstructRenderer(Qwen3Renderer):
    """
    Renderer for Qwen3 instruct 2507 models. Unlike the earlier Qwen3 models, these models do not
    use the <think> tag at all.

    Inherits from Qwen3Renderer. ThinkingPart in content is still handled (rendered as
    <think>...</think>) in case the conversation includes thinking.
    """

    frames_thinking = False

    @property
    def has_extension_property(self) -> bool:
        """Qwen3 Instruct always satisfies extension - no thinking to strip from history."""
        # NOTE: If callers include ThinkingPart in history, Qwen3Renderer may still strip it
        # when strip_thinking_from_history=True, so extension can break.
        # This is a rare case that'll only occur if we prompt the instruct model
        # with a conversation from a different model.
        return True


class Qwen3VLRenderer(Qwen3Renderer):
    """
    Vision-language renderer for Qwen3-VL models with thinking support.

    Format like this:
        <|im_start|>system
        You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
        <|im_start|>user
        What can you help me with?<|im_end|>
        <|im_start|>assistant
        <think>

        </think>
        I can help you with...<|im_end|>

    The default strip_thinking_from_history=True matches the non-VL Qwen3Renderer behavior.
    """

    image_processor: ImageProcessor | None

    # Qwen3.5-family templates keep one <|im_start|>user block open around a run of
    # consecutive tool responses (gated on loop.previtem/nextitem); Qwen3/Qwen3-VL
    # templates close each response in its own block.
    groups_consecutive_tool_responses = False

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_processor: ImageProcessor | None = None,
        strip_thinking_from_history: bool = True,
        merge_text_chunks: bool = True,
    ):
        """Initialize the Qwen3 vision-language renderer.

        Args:
            tokenizer (Tokenizer): The tokenizer to use for encoding.
            image_processor (ImageProcessor | None): Processor for converting images
                to model-compatible chunks. Required if messages contain image content.
            strip_thinking_from_history (bool): When True (default), strips thinking
                blocks from historical assistant messages.
            merge_text_chunks (bool): When True (default), merges consecutive text
                parts into a single tokenization unit for HF template compatibility.
        """
        self.tokenizer = tokenizer
        self._content_tokenizer = _content_tokenizer(tokenizer)
        self.image_processor = image_processor
        self.strip_thinking_from_history = strip_thinking_from_history
        self.merge_text_chunks = merge_text_chunks

    def _format_thinking_text(self, thinking: str) -> str:
        """Format a ThinkingPart payload for rendering."""
        return f"<think>{thinking}</think>"

    def _assistant_header_suffix(self, message: Message, ctx: RenderContext) -> str:
        """Additional assistant header text injected before content."""
        return ""

    def _preprocess_message_parts(
        self, message: Message, *, strip_thinking: bool = False
    ) -> list[ImagePart | TextPart]:
        """Convert message content to list form for VL rendering.

        Converts ThinkingPart to <think>...</think> text (or strips if strip_thinking=True).
        Wraps images with vision tokens. Tool calls are in message's tool_calls field.
        """
        content = message["content"]
        if isinstance(content, str):
            base_parts: list[ImagePart | TextPart] = [TextPart(type="text", text=content)]
        else:
            # Convert structured content to ImagePart/TextPart list
            base_parts: list[ImagePart | TextPart] = []
            for p in content:
                if p["type"] == "text":
                    base_parts.append(cast(TextPart, p))
                elif p["type"] == "image":
                    base_parts.append(cast(ImagePart, p))
                elif p["type"] == "thinking" and not strip_thinking:
                    # Render thinking as <think>...</think> text
                    base_parts.append(
                        TextPart(type="text", text=self._format_thinking_text(p["thinking"]))
                    )
                    # else: strip thinking by not appending

        return self._wrap_image_parts(base_parts)

    def _wrap_image_parts(self, parts: list[ImagePart | TextPart]) -> list[ImagePart | TextPart]:
        """Wrap each image with ``<|vision_start|>`` and ``<|vision_end|>``."""
        chunks: list[ImagePart | TextPart] = []
        for content_chunk in parts:
            if content_chunk["type"] == "image":
                chunks.append(TextPart(type="text", text="<|vision_start|>"))

            chunks.append(content_chunk)

            if content_chunk["type"] == "image":
                chunks.append(TextPart(type="text", text="<|vision_end|>"))

        return chunks

    def _wrap_qwen_tool_response_chunks(
        self, chunks: list[ImagePart | TextPart]
    ) -> list[ImagePart | TextPart]:
        """Wrap content chunks in Qwen's <tool_response> tags for multimodal messages."""
        return (
            [TextPart(type="text", text="<tool_response>\n")]
            + chunks
            + [TextPart(type="text", text="\n</tool_response>")]
        )

    def _tool_response_continuation_header(self) -> str:
        """Separator between consecutive tool responses inside one user block.

        Qwen3.5-family templates write ``'\\n<tool_response>\\n'`` per response, so a
        continuation starts with the newline the first response got from its header.
        Subclasses whose responses carry their own trailing newline return ``""``.
        """
        return "\n"

    def _strips_thinking_for(self, message: Message, ctx: RenderContext) -> bool:
        """Whether this message's thinking is stripped from the render.

        Strips history thinking from every non-last assistant message. Note the HF
        templates actually keep reasoning for assistants AFTER the last user message
        (``loop.index0 > ns.last_query_index``) even with preservation off, so this
        over-strips thinking tool-call turns followed by tool results — kept as-is
        for backward compatibility with checkpoints trained on this rendering.
        Nemotron patches around it in render_message; Qwen3.8 overrides this hook.
        """
        return (
            self.strip_thinking_from_history and message["role"] == "assistant" and not ctx.is_last
        )

    def _format_tool_calls_chunks(self, message: Message) -> list[ImagePart | TextPart]:
        """Format tool_calls as output chunks. Override in subclasses for different formats."""
        # Add leading newline to match HF template behavior
        assert "tool_calls" in message, "tool_calls are required to format tool calls"
        return [
            TextPart(
                type="text",
                text="\n"
                + "\n".join(
                    [
                        f"<tool_call>\n{json.dumps(_tool_call_payload(tool_call))}\n</tool_call>"
                        for tool_call in message["tool_calls"]
                    ]
                ),
            )
        ]

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        """Render a message with interleaved text and image content for vision-language models.

        Handles image wrapping with ``<|vision_start|>``/``<|vision_end|>`` tokens,
        thinking block stripping, tool calls, and optional text chunk merging.

        Args:
            message (Message): The chat message, potentially containing image parts.
            ctx (RenderContext): Positional context including index and is_last flag.

        Returns:
            RenderedMessage: Header and output chunks (may include ImageChunks).
        """
        maybe_newline = "\n" if ctx.idx > 0 else ""

        role = self._get_qwen_role_for_message(message)
        grouping = self.groups_consecutive_tool_responses
        prev_is_tool = (
            grouping and ctx.prev_message is not None and ctx.prev_message["role"] == "tool"
        )
        is_tool = message["role"] == "tool"
        if is_tool and prev_is_tool:
            # Continuation of a tool-response run: the template keeps the user block
            # open and writes the next <tool_response> directly.
            header_str = self._tool_response_continuation_header()
        else:
            header_str = f"{maybe_newline}<|im_start|>{role}\n"
            if message["role"] == "assistant":
                header_str += self._assistant_header_suffix(message, ctx)

        output_chunks = self._preprocess_message_parts(
            message, strip_thinking=self._strips_thinking_for(message, ctx)
        )

        # Handle tool response wrapping
        if message["role"] == "tool":
            output_chunks = self._wrap_qwen_tool_response_chunks(output_chunks)

        if "tool_calls" in message:
            output_chunks += self._format_tool_calls_chunks(message)
        next_is_tool = (
            grouping and ctx.next_message is not None and ctx.next_message["role"] == "tool"
        )
        if not (is_tool and next_is_tool):
            # A grouped tool response followed by another tool response leaves the
            # shared user block open; the final response of the run closes it.
            output_chunks += [TextPart(type="text", text="<|im_end|>")]

        if self.merge_text_chunks:
            output_chunks = _merge_consecutive_text_parts(output_chunks)

        output_chunks_encoded: list[tinker.ModelInputChunk] = []
        for x in output_chunks:
            if x["type"] == "image":
                assert self.image_processor is not None, (
                    "image_processor is required to render image content"
                )
                output_chunks_encoded.append(
                    image_to_chunk(
                        image_or_str=x["image"],
                        image_processor=cast(ImageProcessorProtocol, self.image_processor),
                    )
                )
            else:
                output_chunks_encoded.append(
                    tinker.EncodedTextChunk(
                        tokens=self.tokenizer.encode(x["text"], add_special_tokens=False)
                    )
                )

        prefix_str = self._generation_suffix_in_header(message, ctx)
        if prefix_str and header_str.startswith(prefix_str):
            rest = header_str[len(prefix_str) :]
            if rest:
                output_chunks_encoded.insert(
                    0,
                    tinker.EncodedTextChunk(
                        tokens=self.tokenizer.encode(rest, add_special_tokens=False)
                    ),
                )
            header_str = prefix_str

        header = tinker.types.EncodedTextChunk(
            tokens=self.tokenizer.encode(header_str, add_special_tokens=False)
        )
        return RenderedMessage(header=header, output=output_chunks_encoded)

    def _generation_suffix_in_header(self, message: Message, ctx: RenderContext) -> str:
        """How much of this message's header the generation prompt already wrote.

        Empty when the prompt stops before the header does, which is the usual case.
        """
        return ""


class Qwen3VLInstructRenderer(Qwen3VLRenderer):
    """
    Renderer for Qwen3-VL Instruct models.

    Unlike the Qwen3-VL Thinking models, The Qwen3-VL Instruct models do not use the <think> tag.
    """

    frames_thinking = False

    pass
