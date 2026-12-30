"""Connect a manual audio stream to the Mistral Voice Agents SDK."""

import asyncio
import logging
from contextlib import asynccontextmanager

from bridge.call import TOOL_TIMEOUT, CallExpired

log = logging.getLogger("voice-bridge")
CREATE_TIMEOUT = 10
CONNECT_TIMEOUT = 12
CLOSE_TIMEOUT = 12


def live_backend(key):
    from mistralai.client import Mistral
    from mistralai.extra.voice_agents import function_tool

    @asynccontextmanager
    async def open_room(call):
        from livekit import rtc

        # Importing LiveKit alone leaves its native runtime uninitialized.
        # A native abort after sessions.init() could strand a billable room.
        source = rtc.AudioSource(48000, 1)
        async with asyncio.timeout(3):
            await source.aclose()

        with Mistral(api_key=key, retry_config=None, timeout_ms=8000) as client:
            async with client, session(call, client.audio.sessions, function_tool) as room:
                yield room

    return open_room


async def release(room, connecting):
    # A fatal event makes the SDK start its own close. A concurrent close()
    # returns immediately, so keep the HTTP client alive until wait() settles.
    try:
        async with asyncio.timeout(CLOSE_TIMEOUT):
            if connecting is not None:
                connecting.cancel()
                await asyncio.gather(connecting, return_exceptions=True)
            await room.close()
            await room.wait()
    except TimeoutError:
        log.error("Room cleanup timed out. Check active Mistral sessions.")


@asynccontextmanager
async def session(call, sessions, function_tool):
    def handler(name):
        @function_tool(name=name)
        async def dispatch(**kwargs):
            return await call.invoke(name, kwargs)

        return dispatch

    def error(event):
        if event.fatal:
            call.failed.set()
        if event.code == "session_delete_failed":
            log.error("Mistral did not confirm room cleanup. Check active sessions.")
        else:
            log.warning("Mistral reported a %s error.", "fatal" if event.fatal else "recoverable")

    async def create():
        # Use iOS's JSON Schemas. The **kwargs handlers alone do not describe
        # the required "text" field. Never retry a billable creation request.
        tools = [
            {"type": "function", "function": spec, "timeout_ms": (TOOL_TIMEOUT + 5) * 1000}
            for spec in call.tools.values()
        ]
        # Native setup can block the event loop past the call timeout.
        # Check inside the shielded task before starting a billable request.
        if asyncio.get_running_loop().time() >= call.deadline:
            raise CallExpired
        try:
            async with asyncio.timeout(CREATE_TIMEOUT):
                room = await sessions.init(
                    instructions=call.instructions,
                    llm={"model": "mistral-small-latest"},
                    stt={
                        "model": "voxtral-mini-transcribe-realtime-3",
                        "turn_detection": {"start_threshold": 0.75},
                    },
                    tts={"model": "voxtral-mini-tts-3", "voice_id": "voice_592"},
                    turn={"allow_interruptions": True},
                    tools=tools,
                    function_handlers=[handler(name) for name in call.tools],
                    audio_interface=None,
                    retries=None,
                )
        except Exception:  # No session ID available to close.
            log.warning("Room creation unconfirmed. Check active sessions before retrying.")
            raise
        room.on("error", error)
        return room

    # If the phone hangs up during the POST, finish the bounded request so
    # we can release the room even if it never connected.
    creation = asyncio.create_task(create())
    connecting = None
    try:
        room = await asyncio.shield(creation)
        room.on("audio", call.audio)
        room.on("transcript", call.transcript)
        room.on("agent_state_changed", call.state_changed)
        room.on("tool_call_started", call.tool_started)
        room.on("tool_call_ended", call.tool_ended)
        connecting = asyncio.create_task(room.connect())
        async with asyncio.timeout(CONNECT_TIMEOUT):
            await asyncio.shield(connecting)
        yield room
    finally:

        async def cleanup():
            room = await creation
            await release(room, connecting)

        closing = asyncio.create_task(cleanup())
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            await closing
            raise
