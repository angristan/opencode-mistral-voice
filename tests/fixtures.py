"""Synthetic iOS frames and LiveKit grants."""

import asyncio
import base64
import json
from datetime import UTC, datetime

KEY = "test-fixture-" * 4
SETUP = {
    "model": "models/gemini-3.8-live",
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


def participant(**claims):
    body = {
        "exp": int(datetime.now(UTC).timestamp()) + 60,
        "video": {"roomJoin": True, "room": "synthetic-room"},
    } | claims
    data = base64.urlsafe_b64encode(json.dumps(body).encode()).decode().rstrip("=")
    return f"test.{data}.synthetic"
