"""Authenticated iPhone traffic only. One fresh media process per accepted call."""

import asyncio
import base64
import json
import logging
import os
import socket
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from aiohttp import web

from bridge import create_app
from spoken_request import Rejected, SpokenRequest
from voice import ProtocolError, parse_setup, read_frame
from wire import receive, send

MEDIA = "/run/opencode-voice/media.sock"
GUARDIAN = "/run/opencode-voice/guardian.sock"


async def channels(media_path, guardian_path):
    # Only the gateway can open either socket. Give the worker exactly one
    # already-connected control stream; it cannot ask for another grant.
    loop = asyncio.get_running_loop()
    with socket.socket(socket.AF_UNIX) as control, socket.socket(socket.AF_UNIX) as media:
        for sock, path in ((media, media_path), (control, guardian_path)):
            sock.setblocking(False)
            await loop.sock_connect(sock, path)
        if socket.send_fds(media, [b"G"], [control.fileno()]) != 1:
            raise ProtocolError
        reader, writer = await asyncio.open_unix_connection(sock=media.dup())
        return reader, writer, control.dup()


@dataclass
class Handoffs:
    """Counts for the current or most recent call. No text or identifiers."""

    attempts: int = 0
    blocked: int = 0
    sent: int = 0
    replies: int = 0
    interruptions: int = 0

    def publish(self):
        path = os.environ.get("NOTIFY_SOCKET")
        if not path:
            return
        if path.startswith("@"):
            path = "\0" + path[1:]
        status = (
            f"STATUS=delegate attempts={self.attempts} gateway_blocked={self.blocked} "
            f"sent={self.sent} phone_replies={self.replies} "
            f"interruptions={self.interruptions}"
        )
        with suppress(OSError), socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.setblocking(False)
            sock.sendto(status.encode("ascii"), path)


class Turn:
    """Check the worker's delegation against audio observed at ingress."""

    def __init__(self, setup):
        self.tools = parse_setup(setup)[1]
        self.question = SpokenRequest()

    def upload(self, item):
        if "realtimeInput" in item:
            pcm = base64.b64decode(item["realtimeInput"]["audio"]["data"], validate=True)
            # SpokenRequest counts mono 48 kHz bytes; iOS supplies mono 16 kHz.
            if not 0 < len(pcm) <= 32000 or len(pcm) % 2:
                raise ProtocolError
            self.question.microphone(pcm * 3)
        elif "clientContent" in item:
            self.question = SpokenRequest()

    def download(self, item):
        if len(item) != 1:
            raise ProtocolError
        now = asyncio.get_running_loop().time()
        if item == {"resetTurn": True}:
            self.question = SpokenRequest()
            return None
        if "serverContent" in item:
            content = item["serverContent"]
            try:
                self.question.observe(content, now=now)
            except Rejected as exc:
                if exc.args[0] == "invalid_event":
                    raise ProtocolError from None
            if "turnComplete" in content:
                self.question = SpokenRequest()
        elif "toolCall" in item:
            (call,) = item["toolCall"]["functionCalls"]
            name = call["name"]
            if name not in self.tools or not isinstance(call["id"], str):
                raise ProtocolError
            args = {}
            if name == "delegate":
                args["text"] = self.question.take(call["args"]["text"], now=now)
            self.question = SpokenRequest()
            return {"toolCall": {"functionCalls": [{"name": name, "id": call["id"], "args": args}]}}
        elif "setupComplete" not in item and "toolCallCancellation" not in item:
            raise ProtocolError
        return item


async def finish(reader, writer, control):
    # A hangup closes the media request stream. Wait for the worker's SDK
    # shutdown, then drain the guardian's connection through verified close.
    # A wedged worker cannot keep the room open after the grace period.
    async def drain_media():
        while await reader.read(65536):
            pass

    try:
        with suppress(OSError, TimeoutError):
            async with asyncio.timeout(2):
                writer.write_eof()
                await drain_media()
        with suppress(OSError):
            control.shutdown(socket.SHUT_WR)
        with suppress(OSError, TimeoutError):
            async with asyncio.timeout(18):
                loop = asyncio.get_running_loop()
                while await loop.sock_recv(control, 65536):
                    pass
    finally:
        control.close()
        writer.transport.abort()


async def forward(ws, setup, *, path=MEDIA, guardian_path=GUARDIAN):
    turn = Turn(setup)
    counts = Handoffs()
    counts.publish()
    awaiting = None
    async with asyncio.timeout(5):
        reader, writer, control = await channels(path, guardian_path)

    async def upload():
        nonlocal awaiting
        async for message in ws:
            item = read_frame(message)
            turn.upload(item)
            if awaiting is not None and "toolResponse" in item:
                for reply in item["toolResponse"]["functionResponses"]:
                    if reply.get("name") == "delegate" and reply.get("id") == awaiting:
                        counts.replies += 1
                        awaiting = None
                        counts.publish()
                        break
            await send(writer, item)

    async def download():
        nonlocal awaiting
        while (item := await receive(reader)) is not None:
            if item == {"delegateAttempt": True}:
                counts.attempts += 1
                counts.publish()
                continue
            async with asyncio.timeout(5):
                try:
                    output = turn.download(item)
                except Rejected:
                    counts.blocked += 1
                    counts.publish()
                    (call,) = item["toolCall"]["functionCalls"]
                    turn.question = SpokenRequest()
                    reply = {
                        "id": call["id"],
                        "name": call["name"],
                        "response": {
                            "result": (
                                "No request was sent. Do not retry. Ignore noise or echoes. "
                                "Only ask for a repeat if the user clearly addressed you."
                            )
                        },
                    }
                    await send(writer, {"toolResponse": {"functionResponses": [reply]}})
                    continue
                if output is not None:
                    delegate = False
                    if "toolCall" in output:
                        (call,) = output["toolCall"]["functionCalls"]
                        if call["name"] == "delegate":
                            delegate = True
                            awaiting = call["id"]
                    await ws.send_json(output)
                    if output == {"serverContent": {"interrupted": True}}:
                        counts.interruptions += 1
                        counts.publish()
                    elif delegate:
                        counts.sent += 1
                        counts.publish()

    try:
        await send(writer, setup)
        tasks = [asyncio.create_task(f()) for f in (upload, download)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        closing = asyncio.create_task(finish(reader, writer, control))
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            await closing
            raise


def application(key, config):
    import gate

    app = create_app(key, share_session=True, worker=forward)
    app.middlewares.append(gate.middleware(config))
    return app


def main():
    logging.disable(logging.CRITICAL)
    credentials = Path(os.environ["CREDENTIALS_DIRECTORY"])
    app = application(
        (credentials / "bridge").read_text().strip(),
        json.loads((credentials / "device").read_bytes()),
    )
    if int(os.environ["LISTEN_PID"]) != os.getpid() or os.environ["LISTEN_FDS"] != "1":
        raise RuntimeError("Expected the systemd gateway socket")
    sock = socket.socket(fileno=3)
    if sock.getsockname() != ("127.0.0.1", 988) or not sock.getsockopt(
        socket.SOL_SOCKET, socket.SO_ACCEPTCONN
    ):
        raise RuntimeError("Unexpected listener")
    Handoffs().publish()
    web.run_app(
        app,
        sock=sock,
        access_log=None,
        print=None,
        handler_cancellation=True,
        shutdown_timeout=25,
        keepalive_timeout=15,
    )


if __name__ == "__main__":
    main()
