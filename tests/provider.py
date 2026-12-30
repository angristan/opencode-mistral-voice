"""Simulate Mistral HTTP and LiveKit media for the SDK and broker tests."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from bridge import mistral
from bridge.call import RPC_LIMIT


class LocalAPI:
    """Observe the SDK's real requests and explicitly control their outcomes."""

    def __init__(self):
        self.creates = []
        self.closes = []
        self.updates = asyncio.Queue()
        self.connected = asyncio.Event()
        self.close_started = asyncio.Event()
        self.allow_close = asyncio.Event()
        self.allow_close.set()
        self.create_status = 200
        self.close_status = 204

    async def create(self, request):
        body = await request.json()
        self.creates.append(body)
        if self.create_status != 200:
            return web.Response(status=self.create_status, text="Private API failure")
        return web.json_response(
            {
                "id": "test-room",
                "server_url": "wss://unreachable.invalid",
                "participant_token": "fixture",
                "created_at": "2026-01-01T10:00:00Z",
                "expires_at": "2026-01-01T10:05:00Z",
                "function_tools": body["tools"],
            }
        )

    async def close(self, request):
        self.close_started.set()
        await self.allow_close.wait()
        self.closes.append(request.match_info["room"])
        return web.Response(status=self.close_status)


@asynccontextmanager
async def simulated_provider(*, echo=True):
    from mistralai.client import Mistral

    api = LocalAPI()

    class Transport:
        def __init__(self, _session, *, emit, function_handlers):
            api.rtc = self
            self.emit = emit
            self.functions = {fn.name: fn for fn in function_handlers}
            self.microphone = asyncio.Queue()
            self.closed = False

        async def start(self):
            api.connected.set()

        async def send_audio(self, data):
            if not echo:
                await self.microphone.put(data)
                return
            # Match the SDK mixer's 20 ms blocks of 48 kHz mono PCM16.
            for offset in range(0, len(data), 1920):
                await self.emit("audio", data[offset : offset + 1920])

        async def send_session_update(self, payload):
            if len(payload.encode()) > RPC_LIMIT:
                raise ValueError("RPC payload too large")
            await api.updates.put(json.loads(payload))
            return json.dumps({"ts": 0, "session": api.creates[0] | json.loads(payload)})

        def add_function_handlers(self, handlers):
            self.functions.update((fn.name, fn) for fn in handlers)

        async def close(self):
            self.closed = True

    app = web.Application()
    app.router.add_post("/v1/audio/sessions", api.create)
    app.router.add_delete("/v1/audio/sessions/{room}", api.close)
    api.audio_source = Mock(return_value=SimpleNamespace(aclose=AsyncMock()))
    fake = {
        "livekit": SimpleNamespace(rtc=SimpleNamespace(AudioSource=api.audio_source)),
        "mistralai.extra.voice_agents.transport": SimpleNamespace(LiveKitTransport=Transport),
    }
    async with TestServer(app) as service, asyncio.timeout(12):
        url = str(service.make_url("/")).rstrip("/")

        def local_client(**kwargs):
            return Mistral(server_url=url, **kwargs)

        with patch.dict(sys.modules, fake), patch("mistralai.client.Mistral", local_client):
            api.backend = mistral.live_backend("fixture")
            yield api
