"""Cookbook renderer backed by the ``tml_renderers`` ``Inkling2RoleColon`` renderer."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

import tinker

from tinker_cookbook.renderers.base import Message, ParseTermination, Role, ToolSpec
from tinker_cookbook.renderers.tml_renderers_adapter import TmlRenderersRenderer, TmlRenderInput
from tinker_cookbook.tokenizer_utils import TmlTokenizer, encode_without_special_tokens

if TYPE_CHECKING:
    from tml_renderers import renderer as tml_renderer  # pyright: ignore[reportMissingImports]


class Inkling2RoleColonRenderer(TmlRenderersRenderer):
    renderer_name = "inkling2_role_colon"

    def _build_tml_renderer(self, tml_tokenizer: TmlTokenizer) -> tml_renderer.Renderer:
        tokenizers = import_module("tml_renderers.tokenizers")
        if not isinstance(tml_tokenizer, tokenizers.H200kBaseChatTokenizer):
            raise TypeError(
                f"inkling2_role_colon needs the H200k tokenizer, got {type(tml_tokenizer).__name__}. "
                "Use get_tokenizer('thinkingmachines/Inkling-2-Mini-Base')."
            )
        return import_module("tml_renderers.renderers").Inkling2RoleColon()

    def _parse_error_types(self) -> tuple[type[Exception], ...]:
        return (ValueError,)

    def get_stop_sequences(self) -> list[str]:
        stop = self._tml_renderer.stop()
        if not isinstance(stop, str):
            raise TypeError(f"Expected the inkling2_role_colon stop() to return str, got {stop!r}")
        return [stop]

    def create_conversation_prefix_with_tools(
        self, tools: list[ToolSpec], system_prompt: str = ""
    ) -> list[Message]:
        if tools:
            raise NotImplementedError("inkling2_role_colon does not support tool calling")
        return super().create_conversation_prefix_with_tools(tools, system_prompt)

    def build_generation_prompt(
        self,
        messages: list[Message] | TmlRenderInput,
        role: Role = "assistant",
        prefill: str | None = None,
    ) -> tinker.ModelInput:
        # A base model continues a prefill as plain text, as RoleColonRenderer does.
        prompt = super().build_generation_prompt(messages, role)
        if not prefill:
            return prompt
        prefill_chunk = tinker.types.EncodedTextChunk(
            tokens=encode_without_special_tokens(self.tokenizer, prefill)
        )
        return tinker.ModelInput(chunks=[*prompt.chunks, prefill_chunk])

    def _response_stopped(self, response: list[int], saw_end: bool) -> bool:
        # The parser also ends a cut-off response with ModelEndSampling, and Python cannot see
        # that it is synthetic. Only EOS or the sampled stop string ends the turn.
        if not saw_end:
            return False
        if response and response[-1] == self.tokenizer.eos_token_id:
            return True
        return self.get_stop_sequences()[0] in self._decode_or_empty(response)

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        message, termination = super().parse_response(response)
        ended_with_eos = bool(response) and response[-1] == self.tokenizer.eos_token_id
        if termination == ParseTermination.MALFORMED:
            empty_turn_end = self._empty_turn_end(response, ended_with_eos)
            if empty_turn_end is not None:
                return Message(role="assistant", content=""), empty_turn_end
        if termination == ParseTermination.STOP_SEQUENCE and ended_with_eos:
            return message, ParseTermination.EOS
        return message, termination

    def _empty_turn_end(self, response: list[int], ended_with_eos: bool) -> ParseTermination | None:
        # The wheel parser raises on a turn with no text; role_colon returns an empty message.
        if ended_with_eos:
            body, end = self._decode_or_empty(response[:-1]), ParseTermination.EOS
        else:
            text = self._decode_or_empty(response)
            stop = self.get_stop_sequences()[0]
            if stop not in text or stop in self._decode_or_empty(response[:-1]):
                return None
            body, end = text[: text.index(stop)], ParseTermination.STOP_SEQUENCE
        return end if not body.strip() else None
