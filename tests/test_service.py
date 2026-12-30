"""Private service wiring; all network traffic stays on local Unix sockets."""

import asyncio
import copy
import dataclasses
import functools
import json
import socket
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp.test_utils import TestClient, TestServer

import gateway
import guardian
import worker
from bridge.protocol import ProtocolError
from bridge.server import SOCKET_PATH, TOKEN_PATH, create_app
from bridge.spoken_request import Rejected
from bridge.wire import receive as read_packet
from tests.fixtures import KEY, SETUP, mic, participant, receive
from tests.provider import simulated_provider


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_stock_preamble_expires_the_request(self):
        call = worker.SharedCall(SETUP, share_session=True)
        call.transcript(SimpleNamespace(role="user", id="a", content="Check tests", final=True))
        call.state_changed(SimpleNamespace(state="speaking"))
        call.state_changed(SimpleNamespace(state="listening", old_state="speaking"))
        result = await call.invoke("delegate", {"text": "Check tests"})
        self.assertIn("No current spoken request", result)
        frames = []
        while not call.outgoing.empty():
            frames.append(call.outgoing.get_nowait()[1])
        self.assertIn({"delegateAttempt": True}, frames)
        self.assertFalse(any("toolCall" in frame for frame in frames))

    async def test_delegate_before_speaking_keeps_history(self):
        before = (
            "- Before the tool call, in the same turn, react once. Never start work in silence."
        )
        after = "- After acknowledging a `delegate` call, go quiet."
        history = f"# Session So Far\n\nQuoted policy:\n{before}\n{after}"
        prompt = f"# Conversation Flow\n\n{before}\n- Keep approvals.\n{after}\n\n{history}"
        setup = {**SETUP, "systemInstruction": {"parts": [{"text": prompt}]}}
        call = worker.SharedCall(setup, share_session=True)
        policy, context = call.instructions.split("# Session So Far")
        self.assertEqual("# Session So Far" + context, history)
        self.assertIn("call `delegate` immediately, before speaking", policy)
        self.assertIn("Keep approvals.", policy)
        self.assertNotIn(before, policy)
        self.assertNotIn(after, policy)

    async def test_live_questions_in_drafts_and_existing_chats(self):
        fallback = "For anything else you do not know, say unknown rather than guessing."
        identity = "Your voice layer is Gemini Live (gemini-3.8-live) from Google"
        for attachment, heading in (
            ("a new coding session", "# Previous Voice Call"),
            ("an existing session", "# Session So Far"),
            ("an existing session", "# Call Memory"),
        ):
            with self.subTest(attachment=attachment, heading=heading):
                context = f"{heading}\n{identity}. {fallback}\nIs the train running on time?"
                prompt = (
                    f"# Role & Objective\n\nYou are attached to {attachment}.\n"
                    f"{identity}, inside OpenCode. {fallback}\n"
                    "Screen policy: The screen is visible.\n"
                    "You cannot approve permissions.\n\n" + context
                )
                setup = {**SETUP, "systemInstruction": {"parts": [{"text": prompt}]}}
                schema = copy.deepcopy(
                    setup["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]
                )
                call = worker.SharedCall(setup, share_session=True)
                policy, history = call.instructions.split(heading, 1)
                self.assertEqual(heading + history, context)
                self.assertNotIn(fallback, policy)
                self.assertIn(attachment, policy)
                self.assertIn("The screen is visible.", policy)
                self.assertIn("You cannot approve permissions.", policy)
                self.assertIn("Today's news", policy)
                self.assertLess(policy.index("call the delegate tool"), policy.index(attachment))
                self.assertIn("news", call.tools["delegate"]["description"])
                self.assertEqual(call.tools["delegate"]["parameters"], schema)
                self.assertIsNone(call.pending)
                self.assertTrue(call.outgoing.empty())

    async def test_status_is_numeric_and_optional(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = folder + "/notify"
        with patch.dict(gateway.os.environ, NOTIFY_SOCKET=path):
            counts = gateway.Handoffs(attempts=3, blocked=1, sent=2, replies=1)
            counts.publish()  # A missing manager must not interrupt a call.
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
                receiver.settimeout(1)
                receiver.bind(path)
                counts.publish()
                self.assertEqual(
                    receiver.recv(512),
                    b"STATUS=delegate attempts=3 gateway_blocked=1 sent=2 phone_replies=1 interruptions=0",
                )

    async def test_broken_packet(self):
        for packet in (b"\x00", b"\x00" * 4, b"\xff" * 4):
            reader = asyncio.StreamReader()
            reader.feed_data(packet)
            reader.feed_eof()
            with self.assertRaises(ProtocolError):
                await read_packet(reader)

    async def test_delegation_requires_100_ms_at_the_phone_sample_rate(self):
        caption = {"inputTranscription": {"text": "Status?", "finished": True}}
        call = {"name": "delegate", "id": "test", "args": {"text": "Status?"}}
        request = {"toolCall": {"functionCalls": [call]}}
        for samples in (1599, 1600):
            with self.subTest(samples=samples):
                turn = gateway.Turn(SETUP)
                turn.upload(mic(b"\x00\x04" * 800))
                turn.upload(mic(b"\x00\x04" * (samples - 800)))
                turn.download({"serverContent": caption})
                if samples == 1599:
                    with self.assertRaisesRegex(Rejected, "insufficient_speech"):
                        turn.download(request)
                else:
                    self.assertEqual(turn.download(request), request)

    async def test_gateway_rejects_bad_microphone_frames(self):
        turn = gateway.Turn(SETUP)
        wrong_rate = mic(bytes(3200))
        wrong_rate["realtimeInput"]["audio"]["mimeType"] = "audio/pcm;rate=48000"
        for item in (wrong_rate, mic(b""), mic(b"x"), mic(bytes(32002))):
            with self.assertRaises(ProtocolError):
                turn.upload(item)

    async def test_only_current_spoken_turn(self):
        turn = gateway.Turn(SETUP)
        request = {"name": "delegate", "args": {"text": "later"}, "id": "test"}
        tool = {"toolCall": {"functionCalls": [request]}}

        def caption(text):
            turn.download(
                {"serverContent": {"inputTranscription": {"text": text, "finished": True}}}
            )

        caption("later")
        with self.assertRaises(Rejected):
            turn.download(tool)
        turn.download({"serverContent": {"turnComplete": True}})
        turn.upload(mic(b"\x00\x04" * 1800))
        caption("Do it")
        caption("later")
        result = turn.download(tool)
        self.assertEqual(result["toolCall"]["functionCalls"][0]["args"], {"text": "Do it later"})
        with self.assertRaises(Rejected):
            turn.download(tool)

    async def test_unspoken_turn_cannot_leak_into_next_request(self):
        turn = gateway.Turn(SETUP)
        call = worker.SharedCall(SETUP, share_session=True)
        for text in ("abandoned", "next"):
            turn.upload(mic(b"\x00\x04" * 2000))
            turn.download(
                {"serverContent": {"inputTranscription": {"text": text, "finished": True}}}
            )
            if text == "abandoned":
                call.state_changed(SimpleNamespace(old_state="thinking", state="listening"))
                _, boundary = call.outgoing.get_nowait()
                self.assertIsNone(turn.download(boundary))
        item = {"id": "1", "name": "delegate", "args": {"text": "next"}}
        result = turn.download({"toolCall": {"functionCalls": [item]}})
        self.assertEqual(result["toolCall"]["functionCalls"], [item])

    async def test_hangup_waits_for_guardian(self):
        control, guardian_peer = socket.socketpair()
        media, worker_peer = socket.socketpair()
        with control, guardian_peer, worker_peer:
            for sock in (control, guardian_peer, worker_peer):
                sock.setblocking(False)
            loop = asyncio.get_running_loop()
            reader, writer = await asyncio.open_unix_connection(sock=media)
            async with asyncio.timeout(3), asyncio.TaskGroup() as group:
                closing = group.create_task(gateway.finish(reader, writer, control))
                self.assertEqual(await loop.sock_recv(worker_peer, 1), b"")
                worker_peer.close()
                self.assertEqual(await loop.sock_recv(guardian_peer, 1), b"")
                self.assertFalse(closing.done())
                guardian_peer.close()
                await closing

    async def test_wedged_media_cannot_prevent_guardian_eof(self):
        control, guardian_peer = socket.socketpair()
        media, worker_peer = socket.socketpair()
        with control, guardian_peer, worker_peer, control.dup() as stalled:
            for sock in (control, guardian_peer, worker_peer, stalled):
                sock.setblocking(False)
            loop = asyncio.get_running_loop()
            reader, writer = await asyncio.open_unix_connection(sock=media)
            real_timeout = asyncio.timeout
            async with real_timeout(2), asyncio.TaskGroup() as group:
                with patch("gateway.asyncio.timeout", lambda _: real_timeout(0.1)):
                    closing = group.create_task(gateway.finish(reader, writer, control))
                    self.assertEqual(await loop.sock_recv(guardian_peer, 1), b"")
                    with self.assertRaises(BrokenPipeError):
                        stalled.send(b"another request")
                    self.assertFalse(closing.done())
                    # No acknowledgement from the guardian: its durable marker
                    # remains the final arbiter of admission after this drain.
                    await closing
                    self.assertEqual(control.fileno(), -1)

    @unittest.skipUnless(find_spec("mistralai"), "requires SDK")
    async def test_sequential_calls(self):
        from mistralai.client import Mistral

        statuses = []

        def capture(counts):
            statuses.append(dataclasses.replace(counts))

        self.enterContext(patch.object(gateway.Handoffs, "publish", capture))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        media, control = directory + "/media", directory + "/guardian"
        loop = asyncio.get_running_loop()
        sockets = []
        for path in (media, control):
            sock = self.enterContext(socket.socket(socket.AF_UNIX))
            sock.bind(path)
            sock.listen(1)
            sock.setblocking(False)
            sockets.append(sock)
        app = create_app(
            KEY,
            share_session=True,
            worker=functools.partial(gateway.forward, path=media, guardian_path=control),
        )
        async with TestClient(TestServer(app)) as client, asyncio.timeout(15):
            for timeout in (15000, 30000):
                async with simulated_provider(echo=False) as api, asyncio.TaskGroup() as group:
                    from mistralai.extra.voice_agents import VoiceAgentTranscriptEvent
                    from mistralai.extra.voice_agents.transport import LiveKitTransport

                    LiveKitTransport.wait_for_agent = AsyncMock()
                    LiveKitTransport._room = SimpleNamespace(name="synthetic-room")

                    async def accept_media():
                        peer, _ = await loop.sock_accept(sockets[0])
                        with (
                            peer,
                            await asyncio.to_thread(worker.control_socket, peer) as channel,
                            patch("mistralai.client.Mistral", Mistral),
                        ):
                            peer.setblocking(False)
                            await worker.serve(
                                *await asyncio.open_unix_connection(sock=peer),
                                functools.partial(worker.backend, control_socket=channel),
                            )

                    async def accept_control(timeout=timeout):
                        peer, _ = await loop.sock_accept(sockets[1])
                        reader, writer = await asyncio.open_unix_connection(sock=peer)
                        try:
                            line = await reader.readline()
                            if not line:
                                return
                            body, tools = guardian.create_body(line)
                            api.creates.append(json.loads(body))
                            self.assertEqual(api.creates[0]["instructions"], "Private test context")
                            now = datetime.now(UTC)
                            payload = {
                                "id": "test-room",
                                "server_url": "wss://mock.livekit.cloud",
                                "participant_token": participant(),
                                "created_at": now.isoformat(),
                                "expires_at": (now + timedelta(seconds=120)).isoformat(),
                                "function_tools": [
                                    tool | {"timeout_ms": timeout} for tool in tools
                                ],
                            }
                            writer.write(guardian.grant(payload, tools))
                            self.assertEqual(json.loads(await reader.readline()), {"close": True})
                            writer.write(b'{"closed":true}\n')
                            await writer.drain()
                        finally:
                            writer.close()
                            await writer.wait_closed()

                    group.create_task(accept_media())
                    group.create_task(accept_control())
                    expires = (datetime.now(UTC) + timedelta(seconds=30)).isoformat()
                    async with client.post(
                        TOKEN_PATH,
                        headers={"x-goog-api-key": KEY},
                        json={
                            "uses": 1,
                            "newSessionExpireTime": expires,
                            "bidiGenerateContentSetup": SETUP,
                        },
                    ) as response:
                        token = (await response.json())["name"]
                    ws = await client.ws_connect(SOCKET_PATH, params={"access_token": token})
                    await ws.send_json({"setup": SETUP})
                    self.assertEqual(await receive(ws), {"setupComplete": {}})
                    await ws.send_json(
                        {
                            "clientContent": {
                                "turns": [{"parts": [{"text": "Screen update: fixture"}]}]
                            }
                        }
                    )
                    self.assertIn(
                        "Screen update: fixture", (await api.updates.get())["instructions"]
                    )
                    await api.rtc.emit("audio", b"\x00\x04" * 960)
                    self.assertIn("modelTurn", (await receive(ws))["serverContent"])
                    await api.rtc.emit(
                        "transcript",
                        VoiceAgentTranscriptEvent(
                            id="quiet", role="user", content="quiet", final=True, ts=0
                        ),
                    )
                    self.assertEqual(await receive(ws), {"serverContent": {"interrupted": True}})
                    self.assertIn("inputTranscription", (await receive(ws))["serverContent"])
                    self.assertIn(
                        "Ignore noise or echoes",
                        await api.rtc.functions["delegate"].invoke('{"text":"quiet"}'),
                    )
                    for i in range(2):
                        await ws.send_json(mic(b"\x00\x02" * 2000))
                        await api.rtc.microphone.get()
                        for j, text in enumerate(("What's", "next?")):
                            await api.rtc.emit(
                                "transcript",
                                VoiceAgentTranscriptEvent(
                                    id=f"{i}-{j}", role="user", content=text, final=True, ts=0
                                ),
                            )
                            self.assertIn(
                                "inputTranscription", (await receive(ws))["serverContent"]
                            )
                        task = group.create_task(
                            api.rtc.functions["delegate"].invoke('{"text":"different"}')
                        )
                        item = (await receive(ws))["toolCall"]["functionCalls"][0]
                        self.assertEqual(item["args"], {"text": "What's next?"})
                        await ws.send_json(
                            {
                                "toolResponse": {
                                    "functionResponses": [
                                        {**item, "response": {"result": "Run tests"}}
                                    ]
                                }
                            }
                        )
                        self.assertEqual(await task, "Run tests")
                    self.assertEqual(statuses[-1], gateway.Handoffs(3, 1, 2, 2, interruptions=1))
                    await ws.close()
