"""One systemd Accept=yes connection owns one Mistral session.

An empty $STATE_DIRECTORY/active survives crashes and uncertain REST outcomes.
For recovery, stop the socket and all instances, verify with Mistral that no
room remains active (close any orphan first), then remove active and restart
the socket. Neither the age of the marker nor token expiry proves closure.
"""

import base64
import json
import os
import re
import signal
import socket
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime, timedelta
from http.client import HTTPSConnection
from pathlib import Path
from urllib.parse import quote

SESSIONS = "/v1/audio/sessions"
REQUEST_LIMIT = 512 * 1024
GRANT_LIMIT = 128 * 1024
CONFIG = {
    "llm": {"model": "mistral-small-latest"},
    "stt": {
        "model": "voxtral-mini-transcribe-realtime-3",
        "turn_detection": {"start_threshold": 0.75},
    },
    "tts": {"model": "voxtral-mini-tts-3", "voice_id": "voice_592"},
    "turn": {"allow_interruptions": True},
}


def require(condition):
    if not condition:
        raise ValueError


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def create_body(line):
    require(len(line) <= REQUEST_LIMIT and line.endswith(b"\n"))
    data = json.loads(line.decode())
    require(data.keys() == CONFIG.keys() | {"instructions", "tools"})
    require(all(data[k] == v for k, v in CONFIG.items()))
    require(data["turn"]["allow_interruptions"] is True)
    require(isinstance(data["instructions"], str) and data["instructions"].strip())
    require(isinstance(data["tools"], list))
    names = {"delegate", "end_voice_session"}
    for tool in data["tools"]:
        require(tool.keys() == {"type", "function", "timeout_ms"})
        require(
            tool["type"] == "function"
            and type(tool["timeout_ms"]) is int
            and tool["timeout_ms"] == 30000
        )
        fn = tool["function"]
        require(fn.keys() <= {"name", "description", "parameters", "strict"})
        names.remove(fn["name"])
        require(isinstance(fn["description"], str) and fn.get("strict", False) is False)
        require(fn["parameters"]["type"] == "object")
    require(not names)
    # Forward only the parsed representation, even for duplicate JSON keys.
    return encode(data), data["tools"]


def check_participant(token, now):
    # Scope check on the provider's TLS response; LiveKit verifies the signature.
    require(24 <= len(token) <= 24576 and re.fullmatch(r"[\w-]+\.[\w-]+\.[\w-]+", token, re.ASCII))
    payload = token.split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    video = claims["video"]
    require(video["roomJoin"] is True)
    room = video["room"]
    require(isinstance(room, str) and 1 <= len(room) <= 512 and room.isprintable())
    require(claims.get("kind", "standard") == video.get("kind", "standard") == "standard")
    require(
        not any(
            claims.get(k) for k in ("sip", "inference", "observability", "roomPreset", "roomConfig")
        )
    )
    allowed = {
        "room",
        "roomJoin",
        "canPublish",
        "canSubscribe",
        "canPublishData",
        "canPublishSources",
        "canUpdateOwnMetadata",
        "kind",
    }
    require(all(k in allowed or v in (False, None, "", []) for k, v in video.items()))
    require(video.get("canSubscribe", True) is True and video.get("canPublish", True) is True)
    require(now < claims["exp"] <= now + 900)


def grant(data, tools):
    require(
        re.fullmatch(
            r"wss://(?=.{1,251}(?::443)?(?:/|$))(?:[a-z0-9][a-z0-9-]*\.)+"
            r"(?:mistral\.ai|livekit\.(?:cloud|run|io))(?::443)?(?:/[a-zA-Z0-9_/-]{0,160})?",
            data["server_url"],
        )
    )
    now = datetime.now(UTC)
    require(datetime.fromisoformat(data["created_at"]) <= now + timedelta(seconds=30))
    require(datetime.fromisoformat(data["expires_at"]) > now)
    check_participant(data["participant_token"], now.timestamp())

    expected = {tool["function"]["name"]: tool for tool in tools}
    effective = []
    for tool in data.get("function_tools") or []:
        require(tool.get("type", "function") == "function" and tool.get("filler") is None)
        fn = tool["function"]
        original = expected.pop(fn["name"])
        require(fn["parameters"] == original["function"]["parameters"] and not fn.get("strict"))
        timeout = tool.get("timeout_ms")
        require(timeout is None or (type(timeout) is int and timeout in (15000, 30000)))
        effective.append(original | {"timeout_ms": timeout})
    require(not expected)
    fields = ("id", "server_url", "participant_token", "created_at", "expires_at")
    body = {k: data[k] for k in fields} | {"function_tools": effective}
    line = encode({"grant": body}) + b"\n"
    require(len(line) <= GRANT_LIMIT)
    return line


@contextmanager
def deadline(seconds):
    # Socket timeouts alone don't bound DNS or a slow stream of response bytes.
    def expired(*_):
        # socket.create_connection catches OSError and tries another address.
        raise RuntimeError

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def request(key, method, path, seconds, body=None):
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    with deadline(seconds), closing(HTTPSConnection("api.mistral.ai", timeout=seconds)) as conn:
        conn.request(method, path, body=body, headers=headers)
        with conn.getresponse() as response:
            # GET can include the entire transcript of a long call.
            limit = 4 * 1024 * 1024 if method == "GET" else REQUEST_LIMIT
            raw = response.read(limit + 1)
            require(len(raw) <= limit)
            return response.status, raw


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def reserve(marker):
    state = marker.parent.stat()
    require(state.st_uid == os.geteuid() and state.st_mode & 0o777 == 0o700)
    with marker.open("xb") as f:
        os.fsync(f.fileno())
    sync_directory(marker.parent)


def close_room(key, room, marker):
    path = SESSIONS + "/" + quote(room, safe="")
    status, _ = request(key, "POST", path + "/close", 5)
    require(status == 204)
    status, raw = request(key, "GET", path, 3)
    require(status == 200)
    data = json.loads(raw)
    require(data["id"] == room and data["status"] == "ended")
    require(type(data["num_participants"]) is int and data["num_participants"] == 0)
    marker.unlink()
    sync_directory(marker.parent)


def serve(peer):
    room = None
    granted = closed = False
    try:
        with peer.makefile("rb") as reader:
            with deadline(10):
                body, tools = create_body(reader.readline(REQUEST_LIMIT + 1))
            key = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "mistral").read_text().strip()
            require(re.fullmatch(r"[!-~]{12,256}", key))
            marker = Path(os.environ["STATE_DIRECTORY"]) / "active"
            reserve(marker)
            status, raw = request(key, "POST", SESSIONS, 7, body)
            # An HTTP error does not prove that no room was allocated.
            require(200 <= status < 300)
            data = json.loads(raw)
            identifier = data["id"]
            require(isinstance(identifier, str) and 1 <= len(identifier) <= 512)
            require(identifier not in (".", "..") and identifier.isprintable())
            room = identifier
            require(status == 200)
            line = grant(data, tools)
            with deadline(2):
                peer.sendall(line)
            granted = True
            # A healthy worker can stay silent indefinitely. Bound a partial line.
            first = reader.read(1)
            if first:
                with deadline(2):
                    line = first + reader.readline(63)
                    require(line.endswith(b"\n") and json.loads(line) == {"close": True})
    except Exception:  # noqa: BLE001 -- never return provider or protocol details
        if not granted:
            with suppress(Exception), deadline(2):
                peer.sendall(b'{"error":true}\n')
    finally:
        if room is not None:
            with suppress(Exception):
                close_room(key, room, marker)
                closed = True
        if granted:
            with suppress(Exception), deadline(2):
                peer.sendall(encode({"closed": closed}) + b"\n")


def main():
    with socket.socket(fileno=0) as peer:
        require(peer.family == socket.AF_UNIX and peer.type == socket.SOCK_STREAM)
        peer.setblocking(True)

        def stop(*_):
            # Let an in-flight create return its ID and finish cleanup on shutdown.
            with suppress(OSError):
                peer.shutdown(socket.SHUT_RDWR)

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, stop)
        serve(peer)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 -- keep tracebacks out of the service journal
        raise SystemExit(1) from None
