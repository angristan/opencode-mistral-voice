"""Use the pinned Python SDK against a local API and in-memory LiveKit stand-in."""

import asyncio
import json
import sys
import unittest
from contextlib import asynccontextmanager
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

import mistral_voice
from test_bridge import SETUP
from voice import RPC_LIMIT, Call, CallExpired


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
            api.backend = mistral_voice.live_backend("fixture")
            yield api


@unittest.skipUnless(find_spec("mistralai"), "requires the Mistral SDK, no RTC dependencies")
class SDKTest(unittest.IsolatedAsyncioTestCase):
    async def test_native_audio_failure_prevents_room_creation(self):
        for stage in ("initialize", "close"):
            with self.subTest(stage=stage):
                async with simulated_provider() as api:
                    failure = RuntimeError("local audio unavailable")
                    if stage == "initialize":
                        api.audio_source.side_effect = failure
                    else:
                        api.audio_source.return_value.aclose.side_effect = failure
                    with self.assertRaisesRegex(RuntimeError, "local audio unavailable"):
                        async with api.backend(Call(SETUP, share_session=False)):
                            self.fail("Opened a room without working local audio")
                    self.assertEqual(api.creates, [])
                    self.assertEqual(api.closes, [])
                    self.assertFalse(api.connected.is_set())

    async def test_budget_expires_during_audio_startup(self):
        async with simulated_provider() as api:
            call = Call(SETUP, share_session=False)
            loop = asyncio.get_running_loop()
            started = loop.time()

            async def waiting_phone():
                yield await asyncio.Future()

            async def close_source():
                self.assertLessEqual(started + 10, call.deadline)
                self.assertLessEqual(call.deadline, loop.time() + 10)
                # Simulate a slow native startup without blocking the event loop.
                call.deadline = loop.time()

            api.audio_source.return_value.aclose.side_effect = close_source
            with self.assertRaises(CallExpired):
                await call.run(waiting_phone(), api.backend, seconds=10)
            api.audio_source.return_value.aclose.assert_awaited_once_with()
            self.assertEqual(api.creates, [])
            self.assertFalse(api.connected.is_set())

    async def test_real_sdk_session_and_tool_serialization(self):
        from mistralai.extra.voice_agents import VoiceAgentTranscriptEvent

        call = Call(SETUP, share_session=True)
        async with simulated_provider() as api, api.backend(call) as room:
            api.audio_source.assert_called_once_with(48000, 1)
            api.audio_source.return_value.aclose.assert_awaited_once_with()
            self.assertEqual(len(api.creates), 1)
            body = api.creates[0]
            self.assertEqual(body["instructions"], call.instructions)
            self.assertEqual(
                body["tools"][0]["function"], {**call.tools["delegate"], "strict": False}
            )
            self.assertTrue(body["turn"]["allow_interruptions"])
            self.assertEqual(body["stt"]["turn_detection"], {"start_threshold": 0.75})
            self.assertEqual(body["tts"]["voice_id"], "voice_592")
            self.assertNotIn("language", body["stt"])
            await room.send_audio(b"\x00\x02" * 960)
            _, frame = await call.outgoing.get()
            self.assertIn("modelTurn", frame["serverContent"])
            rtc = api.rtc
            turn = VoiceAgentTranscriptEvent(
                id="user-1", role="user", content="Show my tests", final=True, ts=0
            )
            await rtc.emit("transcript", turn)
            task = asyncio.create_task(
                rtc.functions["delegate"].invoke(json.dumps({"text": "Check tests"}))
            )
            for kind in ("interrupted", "inputTranscription"):
                _, frame = await call.outgoing.get()
                self.assertIn(kind, frame["serverContent"])
            _, frame = await call.outgoing.get()
            tool = frame["toolCall"]["functionCalls"][0]
            self.assertEqual(tool["args"], {"text": "Show my tests"})
            call.complete({**tool, "response": {"result": "Tests passed"}})
            self.assertEqual(await task, "Tests passed")
        self.assertTrue(rtc.closed)
        self.assertEqual(api.closes, ["test-room"])

    async def test_creation_503_is_never_retried(self):
        from mistralai.client.errors import SDKError

        async with simulated_provider() as api:
            api.create_status = 503
            with (
                self.assertLogs("voice-bridge", level="WARNING") as logs,
                self.assertRaises(SDKError),
            ):
                async with api.backend(Call(SETUP, share_session=False)):
                    self.fail("Unexpected connection")
            self.assertNotIn("Private API failure", str(logs.output))
        self.assertEqual(len(api.creates), 1)
        self.assertFalse(api.creates[0]["tools"])
        self.assertNotIn("Private test context", api.creates[0]["instructions"])
        self.assertEqual(api.closes, [])

    async def test_fatal_event_waits_for_sdk_cleanup(self):
        from mistralai.extra.voice_agents import VoiceAgentConnectionError, VoiceAgentErrorEvent

        call = Call(SETUP, share_session=False)
        async with simulated_provider() as api:
            api.allow_close.clear()

            async def cycle():
                async with api.backend(call):
                    await call.failed.wait()

            task = asyncio.create_task(cycle())
            await api.connected.wait()
            error = VoiceAgentErrorEvent(
                source="transport", code="offline", message="sensitive", fatal=True
            )
            with self.assertLogs("voice-bridge", level="WARNING") as logs:
                try:
                    await api.rtc.emit("error", error)
                    await api.close_started.wait()
                    self.assertFalse(task.done())
                finally:
                    api.allow_close.set()
                with self.assertRaises(VoiceAgentConnectionError):
                    await task
            self.assertNotIn("sensitive", str(logs.output))
            self.assertNotIn("cleanup", str(logs.output))
            self.assertEqual(api.closes, ["test-room"])

    async def test_unconfirmed_remote_close_warns_without_retry(self):
        async with simulated_provider() as api:
            api.close_status = 503
            with self.assertLogs("voice-bridge", level="ERROR") as logs:
                async with api.backend(Call(SETUP, share_session=False)):
                    pass
            self.assertIn("did not confirm room cleanup", str(logs.output))
        self.assertEqual(api.closes, ["test-room"])
