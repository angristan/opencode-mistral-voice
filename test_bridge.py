"""Loopback HTTP and WebSocket tests. No provider, microphone or user config."""

import asyncio
import base64
import functools
import json
import math
import struct
import unittest
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer

import mistral_voice
from bridge import SOCKET_PATH, TOKEN_PATH, create_app
from voice import MODEL, Call, echo

KEY = "test-fixture-" * 4
SETUP = {
    "model": MODEL,
    "systemInstruction": {"parts": [{"text": "Private test context"}]},
    "generationConfig": {
        "responseModalities": ["AUDIO"],
        "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Aoede"}}},
    },
    "inputAudioTranscription": {},
    "outputAudioTranscription": {},
    "tools": [
        {
            "functionDeclarations": [
                {
                    "name": "delegate",
                    "description": "Send the request to the active session.",
                    "parametersJsonSchema": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "end_voice_session",
                    "description": "End this call.",
                    "parametersJsonSchema": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            ]
        }
    ],
}


def mic(raw):
    return {
        "realtimeInput": {
            "audio": {"mimeType": "audio/pcm;rate=16000", "data": base64.b64encode(raw).decode()}
        }
    }


def audio(frame):
    part = frame["serverContent"]["modelTurn"]["parts"][0]["inlineData"]
    assert part["mimeType"] == "audio/pcm;rate=24000"
    return base64.b64decode(part["data"], validate=True)


async def receive(ws):
    return await asyncio.wait_for(ws.receive_json(), 2)


class Room:
    """In-memory stand-in for the SDK's manual-audio session."""

    def __init__(self):
        self.events = {}
        self.handlers = {}
        self.closed = asyncio.Event()
        self.inputs = asyncio.Queue()
        self.updates = asyncio.Queue()
        self.attempts = 0

    async def init(self, **kwargs):
        self.attempts += 1
        self.options = kwargs
        return self

    def decorator(self, *, name):
        def register(fn):
            self.handlers[name] = fn
            return fn

        return register

    def on(self, name, fn):
        self.events[name] = fn

    def transcript(self, text, *, role="user", final=True, segment="1"):
        self.events["transcript"](
            SimpleNamespace(
                id=segment,
                role=role,
                content=text,
                final=final,
            )
        )

    def state(self, name):
        self.events["agent_state_changed"](SimpleNamespace(state=name))

    async def connect(self):
        pass

    async def wait(self):
        await self.closed.wait()

    async def update(self, *, instructions):
        self.updates.put_nowait(instructions)

    async def send_audio(self, pcm):
        self.inputs.put_nowait(pcm)

    async def close(self):
        self.closed.set()


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, *, sharing=False, backend=None, **options):
        self.room = Room()
        if backend is None:
            backend = functools.partial(
                mistral_voice.session, sessions=self.room, function_tool=self.room.decorator
            )
        app = create_app(KEY, backend, share_session=sharing, **options)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def mint(self, *, key=KEY, setup=SETUP, ttl=60, expected=200):
        expires = (datetime.now(UTC) + timedelta(seconds=ttl)).isoformat()
        async with self.client.post(
            TOKEN_PATH,
            headers={"x-goog-api-key": key},
            json={"uses": 1, "newSessionExpireTime": expires, "bidiGenerateContentSetup": setup},
        ) as response:
            self.assertEqual(response.status, expected)
            if expected == 200:
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                token = (await response.json())["name"]
                self.assertTrue(token.startswith("auth_tokens/"))
                return token

    async def dial(self, token=None, *, setup=SETUP, ready=True):
        token = token or await self.mint()
        ws = await self.client.ws_connect(SOCKET_PATH, params={"access_token": token})
        await ws.send_json({"setup": setup})
        if ready:
            self.assertEqual(await receive(ws), {"setupComplete": {}})
        return ws

    async def test_echo_streaming_rate_conversion(self):
        await self.start(backend=echo)
        ws = await self.dial()
        raw = struct.pack("<h", 4400) * 320
        for chunk in (raw[:162], raw[162:], raw):
            await ws.send_json(mic(chunk))
        result = b"".join([audio(await receive(ws)) for _ in range(3)])
        self.assertEqual(len(result), 2 * 960)
        self.assertEqual(result[-32:], raw[-32:])
        self.assertEqual(self.room.attempts, 0)
        await ws.close()

    async def test_mint_auth_and_setup_constraints(self):
        await self.start()
        await self.mint(key="wrong", expected=401)
        await self.mint(ttl=-1, expected=400)
        await self.mint(setup={**SETUP, "model": "other"}, expected=400)
        tool = {"name": "other", "description": "x", "parametersJsonSchema": {"type": "object"}}
        await self.mint(setup={**SETUP, "tools": [{"functionDeclarations": [tool]}]}, expected=400)
        token = await self.mint()
        ws = await self.dial(token, setup={**SETUP, "tools": []}, ready=False)
        self.assertIn("error", await receive(ws))
        await ws.close()
        with self.assertRaises(WSServerHandshakeError) as err:
            await self.dial(token)
        self.assertEqual(err.exception.status, 401)
        self.assertEqual(self.room.attempts, 0)

    async def test_private_mode_excludes_session_and_tools(self):
        await self.start()
        ws = await self.dial()
        self.assertNotIn("Private test context", self.room.options["instructions"])
        self.assertFalse(self.room.options["tools"])
        self.assertFalse(self.room.handlers)
        self.assertIsNone(self.room.options["audio_interface"])
        await ws.send_json({"clientContent": {"turns": [{"parts": [{"text": "private"}]}]}})
        await ws.send_json(mic(bytes(640)))
        self.assertEqual(await asyncio.wait_for(self.room.inputs.get(), 1), bytes(1920))
        self.assertTrue(self.room.updates.empty())
        await ws.close()
        await asyncio.wait_for(self.room.closed.wait(), 1)

    async def test_mistral_events_and_interruption(self):
        await self.start()
        ws = await self.dial()
        room = self.room
        room.events["audio"](bytes(1920))
        room.state("speaking")
        room.events["audio"](b"\x00\x04" * 960)
        self.assertEqual(audio(await receive(ws)), b"\x00\x04" * 480)
        room.transcript("Bonjour", role="assistant", final=False)
        room.transcript("Bonjour !", role="assistant")
        self.assertEqual(
            (await receive(ws))["serverContent"]["outputTranscription"],
            {"text": "Bonjour !", "finished": True},
        )
        room.events["audio"](b"\x00\x03" * 960)
        room.transcript("Attends", final=False)
        room.events["audio"](b"\x00\x03" * 960)
        room.transcript("Attendez !")
        room.transcript("Attendez !")
        self.assertEqual(await receive(ws), {"serverContent": {"interrupted": True}})
        self.assertEqual(
            (await receive(ws))["serverContent"]["inputTranscription"],
            {"text": "Attendez !", "finished": True},
        )
        room.state("speaking")
        room.state("listening")
        self.assertEqual(await receive(ws), {"serverContent": {"turnComplete": True}})
        await ws.close()

    async def test_delegate_follows_final_transcript_and_round_trips(self):
        await self.start(sharing=True)
        ws = await self.dial()
        self.assertEqual(set(self.room.handlers), {"delegate", "end_voice_session"})
        spec = self.room.options["tools"][0]["function"]
        self.assertEqual(spec["parameters"]["required"], ["text"])
        self.room.transcript("Regarde", final=False)
        result = asyncio.create_task(self.room.handlers["delegate"](text="Check tests"))
        self.room.transcript("Regarde les tests")
        caption = (await receive(ws))["serverContent"]["inputTranscription"]
        self.assertEqual(caption, {"text": "Regarde les tests", "finished": True})
        call = (await receive(ws))["toolCall"]["functionCalls"][0]
        self.assertEqual(call["args"], {"text": "Regarde les tests"})
        self.assertEqual(call["name"], "delegate")
        await ws.send_json(
            {
                "toolResponse": {
                    "functionResponses": [
                        {
                            "name": "delegate",
                            "id": call["id"],
                            "response": {"result": "[COMPLETE] Green"},
                        }
                    ]
                }
            }
        )
        self.assertEqual(await asyncio.wait_for(result, 1), "[COMPLETE] Green")
        await ws.close()

    async def test_silent_close_and_context_update(self):
        await self.start(sharing=True)
        ws = await self.dial()
        self.room.transcript("Check tests")
        result = asyncio.create_task(self.room.handlers["delegate"](text="Check tests"))
        await receive(ws)
        call = (await receive(ws))["toolCall"]["functionCalls"][0]
        await ws.send_json(
            {
                "toolResponse": {
                    "functionResponses": [
                        {
                            "name": "delegate",
                            "id": call["id"],
                            "response": {"status": "superseded"},
                            "scheduling": "SILENT",
                        }
                    ]
                }
            }
        )
        self.assertIn("superseded", await asyncio.wait_for(result, 1))
        await ws.send_json(
            {
                "clientContent": {
                    "turnComplete": False,
                    "turns": [
                        {"role": "user", "parts": [{"text": "The user closed the web page."}]}
                    ],
                }
            }
        )
        update = await asyncio.wait_for(self.room.updates.get(), 1)
        self.assertIn("Private test context", update)
        self.assertIn("closed the web page", update)
        await ws.close()

    async def test_pending_tool_cancelled_on_hangup(self):
        await self.start(sharing=True)
        ws = await self.dial()
        self.room.transcript("Goodbye")
        result = asyncio.create_task(self.room.handlers["end_voice_session"]())
        await receive(ws)
        call = (await receive(ws))["toolCall"]["functionCalls"][0]
        self.assertEqual(call["name"], "end_voice_session")
        await ws.close()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(result, 1)
        await asyncio.wait_for(self.room.closed.wait(), 1)

    async def test_timeout_does_not_repeat_delegation(self):
        await self.start(sharing=True)
        ws = await self.dial()
        self.room.transcript("Check tests")
        with patch("voice.TOOL_TIMEOUT", 0.05):
            task = asyncio.create_task(self.room.handlers["delegate"](text="Check tests"))
            await receive(ws)
            call = (await receive(ws))["toolCall"]["functionCalls"][0]
            self.assertIn("Do not resubmit", await asyncio.wait_for(task, 1))
            self.assertEqual(await receive(ws), {"toolCallCancellation": {"ids": [call["id"]]}})
        await ws.close()

    async def test_one_attempt_limit_survives_preissued_tokens_and_close(self):
        await self.start(once=True)
        first, second = await self.mint(), await self.mint()
        ws = await self.dial(first)
        await self.mint(expected=429)
        await ws.close()
        await asyncio.wait_for(self.room.closed.wait(), 1)
        with self.assertRaises(WSServerHandshakeError):
            await self.dial(second)
        await self.mint(expected=429)
        self.assertEqual(self.room.attempts, 1)

    async def test_default_call_has_no_timer_and_hangup_still_closes_room(self):
        wait = asyncio.wait
        timeouts = []

        async def watch(tasks, *, timeout, return_when):
            timeouts.append(timeout)
            return await wait(tasks, timeout=timeout, return_when=return_when)

        await self.start(once=True)
        with patch("voice.asyncio.wait", watch):
            ws = await self.dial()
            await ws.send_json(mic(bytes(640)))
            self.assertEqual(await asyncio.wait_for(self.room.inputs.get(), 1), bytes(1920))
            self.assertEqual(timeouts, [None])
            await ws.close()
            await asyncio.wait_for(self.room.closed.wait(), 1)
        await self.mint(expected=429)

    async def test_deadline_closes_room(self):
        await self.start(seconds=0.1)
        ws = await self.dial()
        self.assertIn("time limit", (await receive(ws))["error"]["message"])
        await asyncio.wait_for(self.room.closed.wait(), 1)
        await ws.close()

    async def test_malformed_audio_closes_room(self):
        await self.start()
        ws = await self.dial()
        await ws.send_json(mic(b"\x01"))
        self.assertIn("error", await receive(ws))
        await asyncio.wait_for(self.room.closed.wait(), 1)
        await ws.close()

    async def test_failed_connection_is_closed_and_redacted(self):
        await self.start(once=True)
        with (
            patch.object(self.room, "connect", side_effect=ValueError("sensitive")),
            self.assertLogs("voice-bridge", level="WARNING") as logs,
        ):
            ws = await self.dial(ready=False)
            response = await receive(ws)
            await ws.close()
        self.assertIn("error", response)
        self.assertNotIn("sensitive", str(response) + str(logs.output))
        self.assertTrue(self.room.closed.is_set())
        await self.mint(expected=429)

    async def test_backpressure_is_bounded(self):
        call = Call(SETUP, share_session=False)
        for _ in range(40):
            call.audio(b"\x00\x01" * 960)
        self.assertTrue(call.failed.is_set())
        self.assertEqual(call.outgoing.qsize(), 24)

    async def test_simultaneous_tickets_have_one_owner(self):
        await self.start(once=True)
        urls = [await self.mint(), await self.mint()]
        results = await asyncio.gather(*(self.dial(url) for url in urls), return_exceptions=True)
        failed = [r for r in results if isinstance(r, WSServerHandshakeError)]
        self.assertEqual(len(failed), 1)
        self.assertIn(failed[0].status, {401, 429})
        self.assertEqual(self.room.attempts, 1)
        for ws in results:
            if ws not in failed:
                await ws.close()

    async def test_unused_tickets_expire_and_count_is_bounded(self):
        await self.start()
        # Exercise the actual timer that drops an unused ticket from memory.
        key = await self.mint(ttl=0.1)
        for _ in range(7):
            await self.mint()
        await self.mint(expected=429)
        with self.assertRaises(WSServerHandshakeError) as err:
            await asyncio.wait_for(self.dial_after_expiry(key), 2)
        self.assertEqual(err.exception.status, 401)
        self.assertEqual(self.room.attempts, 0)
        await self.mint()

    async def dial_after_expiry(self, key):
        await asyncio.sleep(0.11)
        await self.dial(key)

    async def test_ordinary_answer_invalidates_delegation(self):
        await self.start(sharing=True)
        ws = await self.dial()
        self.room.transcript("Hello")
        self.room.state("speaking")
        self.room.state("listening")
        request = self.room.handlers["delegate"]
        self.assertIn("No current", await request(text="Unrelated task"))
        self.room.transcript("Hi", segment="2")
        await ws.send_json({"clientContent": {"turns": [{"parts": [{"text": "A new page."}]}]}})
        await asyncio.wait_for(self.room.updates.get(), 1)
        self.assertIn("No current", await request(text="Unrelated task"))
        await ws.close()

    async def test_invocation_cannot_consume_replacement_utterance(self):
        call = Call(SETUP, share_session=True)
        call.transcript(SimpleNamespace(role="user", id="a", content="Open", final=False))
        first = asyncio.create_task(call.invoke("delegate", {"text": "Open the project"}))
        await asyncio.sleep(0)  # Let the handler start waiting on segment a.
        call.transcript(SimpleNamespace(role="user", id="b", content="Never mind", final=True))
        call.transcript(SimpleNamespace(role="user", id="a", content="Open tests", final=True))
        self.assertIn("no longer current", await asyncio.wait_for(first, 1))
        self.assertEqual(call.outgoing.qsize(), 1)
        self.assertFalse(call.pending)

    async def test_retarget_before_new_session_context(self):
        await self.start(sharing=True, once=True)
        ws = await self.dial()
        await ws.send_json(
            {
                "clientContent": {
                    "turns": [
                        {
                            "role": "user",
                            "parts": [{"text": "# Role & Objective\nNew private data"}],
                        }
                    ],
                    "turnComplete": False,
                }
            }
        )
        self.assertIn("session changed", (await receive(ws))["error"]["message"])
        self.assertTrue(self.room.closed.is_set())
        self.assertTrue(self.room.updates.empty())
        await ws.close()
        await self.mint(expected=429)

    async def test_moved_session_during_delegation(self):
        await self.start(sharing=True)
        ws = await self.dial()
        self.room.transcript("Check tests")
        task = asyncio.create_task(self.room.handlers["delegate"](text="Check tests"))
        await receive(ws)
        call = (await receive(ws))["toolCall"]["functionCalls"][0]
        await ws.send_json(
            {
                "toolResponse": {
                    "functionResponses": [
                        {
                            "id": call["id"],
                            "name": call["name"],
                            "scheduling": "SILENT",
                            "response": {"status": "movedSession"},
                        }
                    ]
                }
            }
        )
        self.assertIn("session changed", (await receive(ws))["error"]["message"])
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        await ws.close()

    async def test_large_escaped_context_skipped_without_losing_call(self):
        await self.start(sharing=True)
        ws = await self.dial()
        with self.assertLogs("voice-bridge", level="WARNING") as logs:
            for text in ("界" * 2800, 'Viewing "résumé".'):
                await ws.send_json(
                    {
                        "clientContent": {
                            "turns": [{"role": "user", "parts": [{"text": text}]}],
                            "turnComplete": True,
                        }
                    }
                )
            update = await asyncio.wait_for(self.room.updates.get(), 1)
        self.assertIn("résumé", update)
        self.assertNotIn("界", update + str(logs.output))
        self.assertFalse(self.room.closed.is_set())
        await ws.close()

    async def test_incoming_tool_cancellation_forgets_id(self):
        await self.start(sharing=True)
        ws = await self.dial()
        self.room.transcript("Check tests")
        task = asyncio.create_task(self.room.handlers["delegate"](text="Check tests"))
        await receive(ws)
        call = (await receive(ws))["toolCall"]["functionCalls"][0]
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(await receive(ws), {"toolCallCancellation": {"ids": [call["id"]]}})
        await ws.send_json(
            {
                "toolResponse": {
                    "functionResponses": [
                        {
                            "id": call["id"],
                            "name": "delegate",
                            "response": {"result": "Late reply"},
                        }
                    ]
                }
            }
        )
        await ws.send_json(mic(bytes(640)))
        self.assertEqual(await asyncio.wait_for(self.room.inputs.get(), 1), bytes(1920))
        await ws.close()

    async def test_late_audio_does_not_restart_silence(self):
        call = Call(SETUP, share_session=False)
        call.state_changed(SimpleNamespace(state="speaking"))
        call.state_changed(SimpleNamespace(state="listening"))
        call.audio(b"\x00\x01" * 960)
        for _ in range(50):
            call.audio(bytes(1920))
        self.assertLessEqual(call.outgoing.qsize(), 2)
        self.assertFalse(call.failed.is_set())

    async def test_hangup_during_room_creation_releases_without_connecting(self):
        await self.start(once=True)
        started = asyncio.Event()
        ready = asyncio.Event()
        original_init = self.room.init

        async def slow_init(**options):
            started.set()
            await ready.wait()
            return await original_init(**options)

        with (
            patch.object(self.room, "init", slow_init),
            patch.object(self.room, "connect") as connect,
        ):
            ws = await self.dial(ready=False)
            await asyncio.wait_for(started.wait(), 1)
            await asyncio.wait_for(ws.close(), 1)
            ready.set()
            await asyncio.wait_for(self.room.closed.wait(), 1)
            connect.assert_not_called()
        await self.mint(expected=429)

    async def test_hangup_during_connect(self):
        await self.start(once=True)
        started = asyncio.Event()

        async def slow_connect():
            started.set()
            await asyncio.Future()

        with patch.object(self.room, "connect", slow_connect):
            ws = await self.dial(ready=False)
            await asyncio.wait_for(started.wait(), 1)
            await asyncio.wait_for(ws.close(), 1)
            await asyncio.wait_for(self.room.closed.wait(), 1)
        await self.mint(expected=429)

    async def test_cancel_during_cleanup_waits_for_close(self):
        room = Room()
        closing = asyncio.Event()
        ready = asyncio.Event()

        async def slow_close():
            closing.set()
            await ready.wait()
            room.closed.set()

        async def cycle():
            call = Call(SETUP, share_session=False)
            async with mistral_voice.session(call, room, room.decorator):
                pass

        with patch.object(room, "close", slow_close):
            task = asyncio.create_task(cycle())
            await asyncio.wait_for(closing.wait(), 1)
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            ready.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
            self.assertTrue(room.closed.is_set())

    async def test_unconfirmed_cleanup_logged_and_bounded(self):
        room = Room()
        with (
            patch.object(room, "close"),
            patch("mistral_voice.CLOSE_TIMEOUT", 0.02),
            self.assertLogs("voice-bridge", level="ERROR") as logs,
        ):
            await asyncio.wait_for(mistral_voice.release(room, None), 1)
        self.assertIn("cleanup timed out", str(logs.output))

    async def test_expired_creation_spends_one_attempt(self):
        await self.start(once=True)

        async def blocked(**kwargs):
            await asyncio.Future()

        with (
            patch.object(self.room, "init", blocked),
            patch("mistral_voice.CREATE_TIMEOUT", 0.02),
            self.assertLogs("voice-bridge", level="WARNING") as logs,
        ):
            ws = await self.dial(ready=False)
            self.assertIn("timed out", (await receive(ws))["error"]["message"])
            await ws.close()
        self.assertIn("creation unconfirmed", str(logs.output))
        await self.mint(expected=429)

    async def test_binary_setup_and_voice_identity(self):
        await self.start(sharing=True)
        identity = "Gemini Live (gemini-3.8-live) from Google"
        prompt = f"Your voice layer is {identity}, identify as {identity}.\nQuoted: {identity}"
        setup = {**SETUP, "systemInstruction": {"parts": [{"text": prompt}]}}
        token = await self.mint(setup=setup)
        ws = await self.client.ws_connect(SOCKET_PATH, params={"access_token": token})
        await ws.send_bytes(json.dumps({"setup": setup}).encode("utf-8"))
        self.assertEqual(await receive(ws), {"setupComplete": {}})
        instructions = self.room.options["instructions"]
        self.assertEqual(instructions.count("Mistral Voice Agents"), 2)
        self.assertTrue(instructions.endswith("Quoted: " + identity))
        await ws.close()

    async def test_cancel_from_provider_matches_upstream_id(self):
        await self.start(sharing=True)
        ws = await self.dial()
        self.room.transcript("Check tests")
        events = self.room.events
        events["tool_call_started"](SimpleNamespace(id="new", name="delegate"))
        task = asyncio.create_task(self.room.handlers["delegate"](text="Check tests"))
        await receive(ws)
        call = (await receive(ws))["toolCall"]["functionCalls"][0]
        events["tool_call_ended"](SimpleNamespace(id="old", name="delegate", status="cancelled"))
        self.assertFalse(task.done())
        events["tool_call_ended"](SimpleNamespace(id="new", name="delegate", status="cancelled"))
        self.assertEqual(await receive(ws), {"toolCallCancellation": {"ids": [call["id"]]}})
        self.assertIn("cancelled", await asyncio.wait_for(task, 1))
        await ws.close()

    async def test_microphone_chunk_boundaries_preserve_waveform(self):
        await self.start(backend=echo)
        ws = await self.dial()
        raw = struct.pack("<1600h", *(int(8000 * math.sin(i * math.pi / 20)) for i in range(1600)))
        pieces = (raw[:302], raw[302:1988], raw[1988:])
        for chunk in pieces:
            await ws.send_json(mic(chunk))
        result = b"".join([audio(await receive(ws)) for _ in pieces])
        self.assertEqual(len(result), 4800)
        # 400 Hz produces 40 cycles per 100 ms before and after resampling.
        samples = struct.unpack("<2400h", result)
        self.assertEqual(sum(a <= 0 < b for a, b in pairwise(samples)), 40)
        self.assertGreater(max(samples), 7900)
        await ws.close()

    async def test_cancel_before_final_transcript_never_reaches_phone(self):
        for early_start in (True, False):
            with self.subTest(early_start=early_start):
                call = Call(SETUP, share_session=True)
                first = SimpleNamespace(role="user", id="a", content="Open", final=False)
                call.transcript(first)
                event = SimpleNamespace(name="delegate", id="cancel-me", status="cancelled")
                if early_start:
                    call.tool_started(event)
                task = asyncio.create_task(call.invoke("delegate", {"text": "Open the project"}))
                await asyncio.sleep(0)
                if not early_start:
                    call.tool_started(event)
                call.tool_ended(event)
                call.transcript(
                    SimpleNamespace(role="user", id="a", content="Open tests", final=True)
                )
                self.assertIn("cancelled", await asyncio.wait_for(task, 0.3))
                self.assertFalse(call.pending)
                while not call.outgoing.empty():
                    _, frame = call.outgoing.get_nowait()
                    self.assertIn("inputTranscription", frame["serverContent"])
                self.assertIn(
                    "No current",
                    await asyncio.wait_for(
                        call.invoke("delegate", {"text": "Unrelated task"}), 0.3
                    ),
                )

    async def test_cancel_while_queued_drops_unsent_delegation(self):
        call = Call(SETUP, share_session=True)
        call.transcript(SimpleNamespace(role="user", id="a", content="Open tests", final=True))
        event = SimpleNamespace(name="delegate", id="cancel-me", status="cancelled")
        call.tool_started(event)
        task = asyncio.create_task(call.invoke("delegate", {"text": "Open the project"}))
        await asyncio.wait_for(call.outgoing.get(), 1)  # Final user caption.
        queued = await asyncio.wait_for(call.outgoing.get(), 1)
        self.assertIn("toolCall", queued[1])
        call.outgoing.put_nowait(queued)
        call.tool_ended(event)
        self.assertIn("cancelled", await asyncio.wait_for(task, 1))
        call.content(turnComplete=True)
        sink = asyncio.Queue()
        writer = asyncio.create_task(call.write(SimpleNamespace(send_json=sink.put)))
        try:
            self.assertEqual(
                await asyncio.wait_for(sink.get(), 1), {"serverContent": {"turnComplete": True}}
            )
            self.assertTrue(sink.empty())
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
