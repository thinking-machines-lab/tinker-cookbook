import asyncio
import base64
import json
import logging
from collections.abc import Callable
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

pytest.importorskip("websockets")

from websockets.asyncio.server import ServerConnection, serve

from tinker_cookbook.recipes.harbor_rl import connector as connector_module
from tinker_cookbook.recipes.harbor_rl.connector import (
    Connector,
    InferenceRequest,
    _committed_sse,
)


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def _time_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "handler", "code", "error_type"),
    [
        ("/v1/messages", _refuse, "upstream_error", httpx.ConnectError),
        ("/v1/messages", _time_out, "upstream_timeout", httpx.ReadTimeout),
        ("//other-host/v1/messages", _refuse, "upstream_error", ValueError),
    ],
)
async def test_forwarding_failure_is_logged_with_its_rollout_and_request_ids(
    caplog: pytest.LogCaptureFixture,
    target: str,
    handler: Callable[[httpx.Request], httpx.Response],
    code: str,
    error_type: type[Exception],
) -> None:
    connector = Connector("http://relay.test", "http://proxy.test")
    socket = Mock(send=AsyncMock())
    message = InferenceRequest(
        type="request",
        request_id="req-1",
        rollout_id="rollout-1",
        method="POST",
        target=target,
        headers=[("content-type", "application/json")],
        body_b64=base64.b64encode(b"{}").decode("ascii"),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with caplog.at_level(logging.WARNING, logger=connector_module.__name__):
            await connector._forward(socket, client, message)

    assert [json.loads(call.args[0]) for call in socket.send.await_args_list] == [
        {
            "request_id": "req-1",
            "type": "error",
            "code": code,
            "message": f"Proxy forwarding failed ({error_type.__name__}).",
        }
    ]
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage() == "Proxy forwarding failed for rollout rollout-1 request req-1"
    assert record.exc_info is not None and isinstance(record.exc_info[1], error_type)


@pytest.mark.asyncio
@pytest.mark.parametrize("api_version", ["2099-01-01", None])
async def test_relay_handshake_carries_the_api_version_only_when_one_is_set(
    api_version: str | None,
) -> None:
    api_versions: list[str | None] = []

    async def relay(connection: ServerConnection) -> None:
        assert connection.request is not None
        api_versions.append(connection.request.headers.get("Harbor-API-Version"))
        await connection.wait_closed()

    async with serve(relay, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        connector = Connector(
            f"http://127.0.0.1:{port}", "http://proxy.test", api_version=api_version
        )
        connection = asyncio.create_task(connector.run())
        await asyncio.wait_for(connector.ready.wait(), 5)
        connection.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connection

    assert api_versions == [api_version]


@pytest.mark.asyncio
async def test_forwarding_failure_after_the_sse_stream_started_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    request = httpx.Request(
        "POST",
        "http://proxy.test/r/rollout_id/rollout-1/request_id/req-1/v1/messages?beta=true",
    )

    async def send() -> httpx.Response:
        raise httpx.ReadError("connection reset", request=request)

    pending = asyncio.create_task(send())
    with caplog.at_level(logging.WARNING, logger=connector_module.__name__):
        frames = [chunk async for chunk in _committed_sse(pending, request, "/v1/messages")]

    error = {"type": "api_error", "message": "Proxy forwarding failed (ReadError)."}
    assert frames == [
        ("event: error\ndata: " + json.dumps({"type": "error", "error": error}) + "\n\n").encode()
    ]
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage() == (
        "Proxy forwarding failed for /r/rollout_id/rollout-1/request_id/req-1/v1/messages"
    )
    assert record.exc_info is not None and isinstance(record.exc_info[1], httpx.ReadError)
