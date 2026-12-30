"""Parse Gemini Live setup and microphone frames from OpenCode iOS."""

import base64
import json

from aiohttp import WSMsgType

MODEL = "models/gemini-3.8-live"
TOOL_NAMES = {"delegate", "end_voice_session"}
INPUT_RATE = 16000
CAPTION_TTL = 10


class ProtocolError(Exception):
    """Malformed or unsupported input from the voice client."""


def read_frame(frame):
    try:
        if frame.type in (WSMsgType.TEXT, WSMsgType.BINARY):
            data = json.loads(frame.data)
            if isinstance(data, dict) and len(data) == 1:
                return data
    except (ValueError, RecursionError):
        pass
    raise ProtocolError


def parse_setup(setup):
    if not isinstance(setup, dict) or setup.get("model") != MODEL:
        raise ProtocolError
    try:
        instructions = "\n".join(p["text"] for p in setup["systemInstruction"]["parts"])
        if setup["generationConfig"]["responseModalities"] != ["AUDIO"]:
            raise ProtocolError
        declarations = {}
        for group in setup.get("tools", []):
            for d in group["functionDeclarations"]:
                name = d["name"]
                schema = d["parametersJsonSchema"]
                if (
                    name not in TOOL_NAMES
                    or name in declarations
                    or not isinstance(d["description"], str)
                    or not isinstance(schema, dict)
                    or schema.get("type") != "object"
                ):
                    raise ProtocolError
                declarations[name] = {
                    "name": name,
                    "description": d["description"],
                    "parameters": schema,
                }
        return instructions, declarations
    except (TypeError, KeyError) as exc:
        raise ProtocolError from exc


def microphone_pcm(message):
    """Decode at most one second of mono PCM16 at the phone's input rate."""
    try:
        audio = message["realtimeInput"]["audio"]
        if audio["mimeType"] != f"audio/pcm;rate={INPUT_RATE}":
            raise ProtocolError
        pcm = base64.b64decode(audio["data"], validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise ProtocolError from exc
    if not 0 < len(pcm) <= INPUT_RATE * 2 or len(pcm) % 2:
        raise ProtocolError
    return pcm
