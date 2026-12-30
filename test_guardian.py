"""Offline guardian tests with a real Unix stream and synthetic HTTPS responses."""

import base64
import io
import json
import os
import signal
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import guardian


def tool(name):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "A test function",
            "parameters": {"type": "object"},
            "strict": False,
        },
        "timeout_ms": 30000,
    }


def participant(**claims):
    body = {
        "exp": int(datetime.now(UTC).timestamp()) + 60,
        "video": {"roomJoin": True, "room": "synthetic-room"},
    } | claims
    data = base64.urlsafe_b64encode(guardian.encode(body)).decode().rstrip("=")
    return f"test.{data}.synthetic"


class GuardianTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ, STATE_DIRECTORY=str(directory), CREDENTIALS_DIRECTORY=str(directory)
            )
        )
        self.key = directory / "mistral"
        self.key.write_text("test-only-fixture\n")
        self.marker = directory / "active"
        self.payload = {
            "llm": {"model": "mistral-small-latest"},
            "stt": {
                "model": "voxtral-mini-transcribe-realtime-3",
                "turn_detection": {"start_threshold": 0.75},
            },
            "tts": {"model": "voxtral-mini-tts-3", "voice_id": "voice_592"},
            "turn": {"allow_interruptions": True},
            "instructions": "Private test context",
            "tools": [tool("delegate"), tool("end_voice_session")],
        }
        now = datetime.now(UTC)
        self.created = {
            "id": "test/session",
            "server_url": "wss://mock.livekit.cloud:443/rtc",
            "participant_token": participant(),
            "created_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=60)).isoformat(),
            "function_tools": self.payload["tools"],
        }
        self.ended = {"id": "test/session", "status": "ended", "num_participants": 0}
        self.http = self.enterContext(patch("guardian.HTTPSConnection"))
        self.conn = self.http.return_value
        self.responses = [(200, self.created), (204, None), (200, self.ended)]
        self.conn.getresponse.side_effect = self.response
        self.observed_markers = []

    def response(self):
        self.observed_markers.append(self.marker.read_bytes())
        reply = self.responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        status, data = reply
        response = io.BytesIO(guardian.encode(data) if data is not None else b"")
        response.status = status
        return response

    def exchange(self, line=None, followup=b'{"close":true}\n', *, disconnect=False):
        worker, peer = socket.socketpair()
        output = io.StringIO()
        with worker, peer, redirect_stderr(output), redirect_stdout(output):
            worker.sendall(
                (line if line is not None else guardian.encode(self.payload) + b"\n") + followup
            )
            worker.shutdown(socket.SHUT_WR)
            if disconnect:
                worker.close()
            guardian.serve(peer)
            peer.close()
            self.assertEqual(output.getvalue(), "")
            if not disconnect:
                with worker.makefile("rb") as reader:
                    return [json.loads(line) for line in reader]

    def test_create_and_verify_close(self):
        expected = self.created.copy()
        self.created["unrelated"] = "private"
        self.ended["transcripts"] = ["private"]
        self.assertEqual(self.exchange(), [{"grant": expected}, {"closed": True}])
        self.assertEqual(self.observed_markers, [b"", b"", b""])
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.http.call_count, 3)
        for call in self.http.call_args_list:
            self.assertEqual(call.args, ("api.mistral.ai",))
            self.assertTrue(0 < call.kwargs["timeout"] <= 7)
        path = "/v1/audio/sessions/test%2Fsession"
        create, close, verify = self.conn.request.call_args_list
        self.assertEqual(create.args, ("POST", "/v1/audio/sessions"))
        self.assertEqual(json.loads(create.kwargs["body"]), self.payload)
        self.assertEqual(create.kwargs["headers"]["Authorization"], "Bearer test-only-fixture")
        self.assertEqual(close.args, ("POST", path + "/close"))
        self.assertEqual(verify.args, ("GET", path))
        self.assertIsNone(close.kwargs["body"])
        self.assertIsNone(verify.kwargs["body"])

    def test_require_both_tools(self):
        for tools in ([], self.payload["tools"][:1], self.payload["tools"][1:]):
            self.payload["tools"] = tools
            self.assertEqual(self.exchange(), [{"error": True}])
        self.assertFalse(self.marker.exists())
        self.http.assert_not_called()

    def test_ambiguous_status_blocks_redial(self):
        for status in (400, 401, 403, 429, 500, 503):
            self.responses = [(status, {"detail": "unknown"})]
            self.assertEqual(self.exchange(), [{"error": True}])
            self.assertEqual(self.exchange(), [{"error": True}])
            self.assertTrue(self.marker.exists())
            self.marker.unlink()

    def test_disconnected_worker_still_closes(self):
        self.exchange(followup=b"", disconnect=True)
        self.assertEqual(self.conn.request.call_count, 3)
        self.assertFalse(self.marker.exists())

    def test_shutdown_during_post_finishes_cleanup(self):
        def terminate_on_create():
            if len(self.responses) == 3:
                signal.raise_signal(signal.SIGTERM)
            return self.response()

        self.conn.getresponse.side_effect = terminate_on_create
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))
        worker, peer = socket.socketpair()
        with worker, peer, patch("guardian.socket.socket", return_value=peer) as activated:
            worker.sendall(guardian.encode(self.payload) + b"\n")
            guardian.main()
            activated.assert_called_once_with(fileno=0)
            self.assertEqual(worker.recv(1), b"")
        self.assertEqual(self.conn.request.call_count, 3)
        self.assertFalse(self.marker.exists())

    def test_unexpected_success_with_room_id_is_closed(self):
        self.responses[0] = (201, self.created)
        self.assertEqual(self.exchange(), [{"error": True}])
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.conn.request.call_count, 3)

    def test_invalid_followup_cannot_create_again(self):
        result = self.exchange(followup=guardian.encode(self.payload) + b"\n")
        self.assertEqual(result[-1], {"closed": True})
        self.assertEqual(self.conn.request.call_count, 3)

    def test_invalid_create_never_reserves_or_posts(self):
        for change in (
            {"llm": {"model": "other"}},
            {"tts": self.payload["tts"] | {"voice_id": "other"}},
            {"stt": self.payload["stt"] | {"language": "fr"}},
            {"stt": self.payload["stt"] | {"turn_detection": {}}},
            {"turn": {"allow_interruptions": 1}},
            {"agent_id": "other"},
            {"welcome_message": "hello"},
            {"instructions": []},
            {"tools": [{"type": "web_search"}]},
            {"tools": [tool("delegate") | {"filler": {}}]},
            {"tools": [tool("delegate")] * 2},
            {"tools": [tool("other")]},
        ):
            with self.subTest(change=change):
                line = guardian.encode(self.payload | change) + b"\n"
                self.assertEqual(self.exchange(line, b""), [{"error": True}])
        for line in (b"[]\n", b"\xff\n", guardian.encode(self.payload)):
            self.assertEqual(self.exchange(line, b""), [{"error": True}])
        with patch.object(guardian, "REQUEST_LIMIT", 20):
            self.assertEqual(self.exchange(followup=b""), [{"error": True}])
        self.assertFalse(self.marker.exists())
        self.http.assert_not_called()

    def test_invalid_state_or_key_and_concurrent_guardian(self):
        self.marker.parent.chmod(0o750)
        self.assertEqual(self.exchange(), [{"error": True}])
        self.marker.parent.chmod(0o700)
        self.key.write_text("bad")
        self.assertEqual(self.exchange(), [{"error": True}])
        self.assertFalse(self.marker.exists())
        self.key.write_text("test-only-fixture")
        guardian.reserve(self.marker)
        self.assertEqual(self.exchange(), [{"error": True}])
        self.assertTrue(self.marker.exists())
        self.http.assert_not_called()

    def test_validation_replies_cannot_bypass_reconciliation(self):
        for detail in (
            None,
            "validation",
            {},
            [{"loc": ["body"], "msg": "invalid", "type": "value_error"}],
        ):
            self.responses = [(422, {"detail": detail})]
            self.assertEqual(self.exchange(), [{"error": True}])
            self.assertEqual(self.exchange(), [{"error": True}])
            self.assertTrue(self.marker.exists())
            self.marker.unlink()

    def test_uncertain_create_blocks_new_room(self):
        self.responses = [TimeoutError("private failure")]
        self.assertEqual(self.exchange(), [{"error": True}])
        self.assertEqual(self.exchange(), [{"error": True}])
        self.assertEqual(self.marker.read_bytes(), b"")
        self.assertEqual(self.conn.request.call_count, 1)

    def test_redirect_is_never_followed(self):
        self.responses = [(307, {"detail": "private"})]
        self.assertEqual(self.exchange(), [{"error": True}])
        self.assertEqual(self.conn.request.call_count, 1)
        self.assertTrue(self.marker.exists())

    def test_bad_grant_closes_before_exit(self):
        video = {"roomJoin": True, "room": "test"}
        for change in (
            {"server_url": "ws://mock.livekit.cloud"},
            {"server_url": "wss://mock.livekit.cloud.example.org"},
            {"server_url": "wss://user@mock.livekit.cloud"},
            {"server_url": "wss://mock.livekit.cloud:8443"},
            {"server_url": "wss://mock.livekit.cloud/?data=1"},
            {"participant_token": participant(video=video | {"roomAdmin": True})},
            {"participant_token": participant(video=video | {"room": ""})},
            {"participant_token": participant(video=video | {"canPublish": False})},
            {"participant_token": participant(sip={"admin": True})},
            {"participant_token": participant(exp=0)},
            {"participant_token": participant(exp=10**11)},
            {"expires_at": "2020-01-01T00:00:00Z"},
            {"function_tools": [tool("other")]},
            {"function_tools": []},
        ):
            with self.subTest(change=list(change)):
                self.responses = [(200, self.created | change), (204, None), (200, self.ended)]
                self.assertEqual(self.exchange(), [{"error": True}])
                self.assertFalse(self.marker.exists())
                self.assertEqual(self.responses, [])

    def test_oversize_grant_is_closed(self):
        with patch.object(guardian, "GRANT_LIMIT", 32):
            self.assertEqual(self.exchange(), [{"error": True}])
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.conn.request.call_count, 3)

    def test_uncertain_close_preserves_marker(self):
        for replies in (
            [TimeoutError("private failure")],
            [(500, {"detail": "private"})],
            [(204, None), (200, self.ended | {"id": "different"})],
            [(204, None), (200, self.ended | {"status": "active"})],
            [(204, None), (200, self.ended | {"num_participants": 1})],
        ):
            with self.subTest(replies=replies):
                self.responses = [(200, self.created), *replies]
                self.conn.request.reset_mock()
                self.assertEqual(self.exchange()[-1], {"closed": False})
                self.assertEqual(self.exchange(), [{"error": True}])
                self.assertEqual(self.conn.request.call_count, 1 + len(replies))
                self.assertEqual(self.marker.read_bytes(), b"")
                self.marker.unlink()
