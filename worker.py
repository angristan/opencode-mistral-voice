"""Run one manual-audio session, without access to the Mistral API key."""

import asyncio
import base64
import json
import logging
import os
import socket
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import quote

from aiohttp import WSMsgType

from bridge import mistral
from bridge.call import Call
from bridge.protocol import ProtocolError
from bridge.wire import receive, send

CREATE = "/v1/audio/sessions"


class SharedCall(Call):
    """Reject a queued request superseded before dispatch."""

    def state_changed(self, event):
        if (
            event.state in ("listening", "idle")
            and getattr(event, "old_state", None) == "thinking"
            and not (self.speaking or self.playing)
        ):
            self.send({"resetTurn": True})
        super().state_changed(event)

    async def send_audio(self, pcm):
        async with asyncio.timeout(5):
            await super().send_audio(pcm)

    async def invoke(self, name, args):
        # Best-effort internal diagnostic. Skip it under backpressure.
        if name == "delegate" and self.outgoing.qsize() < self.outgoing.maxsize // 2:
            self.send({"delegateAttempt": True})
        return await super().invoke(name, args)

    async def dispatch(self, ws, message, pending):
        if self.speech is not None or self.failed.is_set():
            pending.result.set_result("Request superseded. Do not retry.")
            return
        await super().dispatch(ws, message, pending)


class Phone:
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer

    async def __aiter__(self):
        while (message := await receive(self.reader)) is not None:
            yield SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps(message))

    async def send_json(self, message):
        await send(self.writer, message)


class Control:
    """The SDK can create once and close only the returned room on this channel."""

    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        self.started = False
        self.room = None
        self.closing = False
        self.short_timeout = False

    async def exchange(self, message, seconds):
        self.writer.write(
            json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
            + b"\n"
        )
        async with asyncio.timeout(seconds):
            await self.writer.drain()
            return json.loads(await self.reader.readline())

    async def request(self, request):
        import httpx2 as httpx

        if (
            request.url.scheme != "https"
            or request.url.host != "api.mistral.ai"
            or request.url.query
        ):
            raise ProtocolError
        if request.method == "POST" and request.url.path == CREATE and not self.started:
            self.started = True
            response = await self.exchange(json.loads(request.content), 9)
            grant = response["grant"]
            self.room = grant["id"]
            part = grant["participant_token"].split(".")[1]
            self.expected_room = json.loads(
                base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))
            )["video"]["room"]
            if any(t.get("timeout_ms") != 30000 for t in grant["function_tools"]):
                self.short_timeout = True
            return httpx.Response(200, json=grant)
        if (
            request.method != "DELETE"
            or not self.room
            or self.closing
            or request.url.raw_path != (CREATE + "/" + quote(self.room, safe="")).encode()
        ):
            raise ProtocolError
        self.closing = True
        if await self.exchange({"close": True}, 10) != {"closed": True}:
            raise ProtocolError
        return httpx.Response(204)


@asynccontextmanager
async def backend(call, *, control_socket):
    import httpx2 as httpx
    from livekit import rtc
    from mistralai.client import Mistral
    from mistralai.extra.voice_agents import function_tool

    # Load the native library before reserving a room.
    async with asyncio.timeout(4):
        source = rtc.AudioSource(48000, 1)
        await source.aclose()
        reader, writer = await asyncio.open_unix_connection(sock=control_socket, limit=128 * 1024)
    try:
        control = Control(reader, writer)

        def deny_sync(_):
            raise ProtocolError

        with httpx.Client(transport=httpx.MockTransport(deny_sync), trust_env=False) as sync:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(control.request), trust_env=False
            ) as client:
                with Mistral(
                    api_key="local-control-socket",
                    client=sync,
                    async_client=client,
                    retry_config=None,
                    timeout_ms=10000,
                ) as sdk:
                    async with (
                        sdk,
                        mistral.session(call, sdk.audio.sessions, function_tool) as room,
                    ):
                        async with asyncio.timeout(6):
                            await room._transport.wait_for_agent()
                        if (
                            room._transport._room.name != control.expected_room
                            or room.id != control.room
                        ):
                            raise ProtocolError
                        if control.short_timeout:
                            call.tool_timeout = 12
                        yield room
    finally:
        # Guardian closes the room even if SDK cleanup or grant validation failed.
        writer.close()
        await writer.wait_closed()


async def serve(reader, writer, provider):
    try:
        async with asyncio.timeout(5):
            setup = await receive(reader)
        if setup is None:
            return
        call = SharedCall(setup, share_session=True)
        await call.run(Phone(reader, writer), provider)
    finally:
        writer.close()
        await writer.wait_closed()


def control_socket(peer):
    peer.settimeout(5)
    tag, fds, flags, _ = socket.recv_fds(peer, 1, 1, socket.MSG_CMSG_CLOEXEC)
    if tag != b"G" or len(fds) != 1 or flags & socket.MSG_CTRUNC:
        raise ProtocolError
    control = socket.socket(fileno=fds[0])
    if control.family != socket.AF_UNIX or control.type != socket.SOCK_STREAM:
        control.close()
        raise ProtocolError
    control.setblocking(False)
    return control


async def main():
    logging.disable(logging.CRITICAL)
    with socket.socket(fileno=os.dup(0)) as peer:
        if peer.family != socket.AF_UNIX or peer.type != socket.SOCK_STREAM:
            raise ProtocolError
        with control_socket(peer) as control:
            peer.setblocking(False)
            await serve(
                *await asyncio.open_unix_connection(sock=peer),
                lambda call: backend(call, control_socket=control),
            )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception:  # noqa: BLE001 -- never log a provider response or session data
        sys.exit(1)
