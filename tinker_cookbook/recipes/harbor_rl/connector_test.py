import asyncio
import base64
import json
import logging
from collections.abc import Callable
from http import HTTPStatus
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import httpx
import pytest

pytest.importorskip("websockets")

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import InvalidStatus
from websockets.http11 import Request, Response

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


@pytest.fixture
def no_reconnect_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(connector_module, "RECONNECT_DELAY", 0)
    monkeypatch.setattr(connector_module, "CONFLICT_RETRY_DELAYS", (0, 0, 0, 0))


class _DroppingRelay:
    """Accept the first connection, drop it, then answer the listed statuses in order."""

    def __init__(self, later_handshakes: list[HTTPStatus]) -> None:
        self.later_handshakes = later_handshakes
        self.connector_ids: list[str | None] = []
        self.reconnected = asyncio.Event()

    def process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        self.connector_ids.append(request.headers.get("X-Harbor-Connector-Id"))
        attempt = len(self.connector_ids) - 1
        status = HTTPStatus.SWITCHING_PROTOCOLS
        if 0 < attempt <= len(self.later_handshakes):
            status = self.later_handshakes[attempt - 1]
        if status == HTTPStatus.SWITCHING_PROTOCOLS:
            return None
        return connection.respond(status, "A client is already connected.\n")

    async def handle(self, connection: ServerConnection) -> None:
        if len(self.connector_ids) == 1:
            await connection.close()
            return
        self.reconnected.set()
        await connection.wait_closed()


@pytest.mark.asyncio
async def test_reconnect_sends_the_same_connector_id(no_reconnect_waits: None) -> None:
    relay = _DroppingRelay([])

    async with serve(relay.handle, "127.0.0.1", 0, process_request=relay.process_request) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        connector = Connector(f"http://127.0.0.1:{port}", "http://proxy.test")
        connection = asyncio.create_task(connector.run())
        await asyncio.wait_for(relay.reconnected.wait(), 5)
        connection.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connection

    assert relay.connector_ids == [connector.connector_id] * 2
    assert UUID(connector.connector_id).version == 4
    assert Connector("http://relay.test", "http://proxy.test").connector_id != (
        connector.connector_id
    )


@pytest.mark.asyncio
async def test_conflict_after_a_drop_is_retried_until_the_relay_accepts(
    no_reconnect_waits: None,
) -> None:
    relay = _DroppingRelay([HTTPStatus.CONFLICT, HTTPStatus.CONFLICT])

    async with serve(relay.handle, "127.0.0.1", 0, process_request=relay.process_request) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        connector = Connector(f"http://127.0.0.1:{port}", "http://proxy.test")
        connection = asyncio.create_task(connector.run())
        await asyncio.wait_for(relay.reconnected.wait(), 5)
        connection.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connection

    assert len(relay.connector_ids) == 4


@pytest.mark.asyncio
async def test_conflict_that_outlasts_the_retries_stops_the_connector(
    no_reconnect_waits: None,
) -> None:
    relay = _DroppingRelay([HTTPStatus.CONFLICT] * 10)

    async with serve(relay.handle, "127.0.0.1", 0, process_request=relay.process_request) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        connector = Connector(f"http://127.0.0.1:{port}", "http://proxy.test")
        with pytest.raises(InvalidStatus) as raised:
            await asyncio.wait_for(connector.run(), 5)

    assert raised.value.response.status_code == 409
    # The first connection, the refused reconnect, then one attempt per retry delay.
    assert len(relay.connector_ids) == 2 + len(connector_module.CONFLICT_RETRY_DELAYS)


@pytest.mark.asyncio
async def test_conflict_on_the_first_connect_is_not_retried(no_reconnect_waits: None) -> None:
    handshakes = 0

    def refuse(connection: ServerConnection, request: Request) -> Response:
        nonlocal handshakes
        handshakes += 1
        return connection.respond(HTTPStatus.CONFLICT, "A client is already connected.\n")

    async def unreachable(connection: ServerConnection) -> None:
        raise AssertionError("the handshake is refused")

    async with serve(unreachable, "127.0.0.1", 0, process_request=refuse) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        connector = Connector(f"http://127.0.0.1:{port}", "http://proxy.test")
        with pytest.raises(InvalidStatus) as raised:
            await asyncio.wait_for(connector.run(), 5)

    assert raised.value.response.status_code == 409
    assert handshakes == 1
