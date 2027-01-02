"""Shared test utilities."""

import pytest


def patch_fake_parsing(monkeypatch: pytest.MonkeyPatch, module: object) -> None:
    """Let a fake that is its own parser drive the parsing helpers that ``module`` imports.

    The fake gives each reply once, so ``decoded_reply`` reuses its message.
    """
    unfinished: dict[tuple[int, ...], object] = {}

    def parse_reply(parser, tokens):
        message, termination = parser.parse_response(list(tokens))
        if termination.is_stop_sequence:
            return message
        unfinished[tuple(tokens)] = message
        raise ValueError("the fake reply did not finish")

    monkeypatch.setattr(module, "parse_reply", parse_reply)
    monkeypatch.setattr(module, "finished_parts", lambda renderer, tokens, error: None)
    monkeypatch.setattr(
        module, "decoded_reply", lambda renderer, tokens: unfinished.pop(tuple(tokens))
    )
