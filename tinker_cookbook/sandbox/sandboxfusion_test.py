import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tinker_cookbook.sandbox.sandboxfusion import SandboxFusionClient


async def _authorization_seen(headers: dict[str, str] | None = None) -> str | None:
    """Send one run to a local fake run_code endpoint; return the Authorization header it got."""
    seen: dict[str, str | None] = {}

    async def run_code(request: web.Request) -> web.Response:
        seen["authorization"] = request.headers.get("Authorization")
        return web.json_response({"status": "Success", "run_result": {"stdout": "hi\n"}})

    app = web.Application()
    app.router.add_post("/run_code", run_code)
    async with TestServer(app) as server:
        client = SandboxFusionClient(url=str(server.make_url("/run_code")), headers=headers)
        try:
            success, _ = await client.run(code="print('hi')", files={}, timeout=5)
        finally:
            await client.close()
    assert success
    return seen["authorization"]


def test_no_authorization_header_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SANDBOX_API_KEY", raising=False)
    assert asyncio.run(_authorization_seen()) is None


def test_sandbox_api_key_is_sent_as_a_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SANDBOX_API_KEY", "test-key")
    assert asyncio.run(_authorization_seen()) == "Bearer test-key"


def test_explicit_headers_take_precedence_over_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SANDBOX_API_KEY", "test-key")
    assert asyncio.run(_authorization_seen({"Authorization": "raw-key"})) == "raw-key"
