"""Length-prefixed JSON on a private, connected Unix socket."""

import asyncio
import json
import struct

from bridge.protocol import ProtocolError

MAX_FRAME = 512 * 1024


async def send(writer, message):
    data = json.dumps(message, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    if len(data) > MAX_FRAME:
        raise ProtocolError
    writer.write(struct.pack("!I", len(data)) + data)
    async with asyncio.timeout(3):
        await writer.drain()


async def receive(reader):
    try:
        header = await reader.readexactly(4)
    except asyncio.IncompleteReadError as exc:
        if exc.partial:
            raise ProtocolError from None
        return None
    size = int.from_bytes(header, "big")
    if not 0 < size <= MAX_FRAME:
        raise ProtocolError
    async with asyncio.timeout(5):
        message = json.loads(await reader.readexactly(size))
    if type(message) is not dict:
        raise ProtocolError
    return message
