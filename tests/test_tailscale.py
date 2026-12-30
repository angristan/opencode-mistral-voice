"""Exercise the gated bridge with synthetic WhoIs replies over a Unix socket."""

import asyncio
import hashlib
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, patch

from aiohttp import WSServerHandshakeError, web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from bridge import tailscale
from bridge.server import SOCKET_PATH, TOKEN_PATH, create_app
from tests.fixtures import KEY, SETUP, receive

HOST = "100.64.0.1:987"
HEADERS = {"Host": HOST, "x-goog-api-key": KEY}
SERVER = {"Node": {"StableID": "server", "Addresses": ["100.64.0.1/32"]}}
PHONE = {
    "Node": {"StableID": "phone", "Addresses": ["fd7a:115c:a1e0::2/128", "100.64.0.2/32"]},
    "UserProfile": {"LoginName": "owner"},
}
CONFIG = {
    "host": HOST,
    "server_id": hashlib.sha256(b"server").hexdigest(),
    "phone_id": hashlib.sha256(b"phone").hexdigest(),
    "owner": hashlib.sha256(b"owner").hexdigest(),
    "self": ["100.64.0.1"],
    "phone": ["100.64.0.2", "fd7a:115c:a1e0::2"],
}
SOCKET = SOCKET_PATH + "?access_token=auth_tokens/" + "a" * 43


class GateTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.lookups = []
        self.reply = SERVER

        async def whois(request):
            self.lookups.append(dict(request.query))
            if isinstance(self.reply, web.Response):
                return self.reply
            if isinstance(self.reply, asyncio.Event):
                await self.reply.wait()
            return web.json_response(self.reply)

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = directory.name + "/tailscaled.sock"
        self.enterContext(patch.object(tailscale, "TAILSCALED", path))
        daemon = web.Application()
        daemon.router.add_get("/localapi/v0/whois", whois)
        runner = web.AppRunner(daemon, access_log=None, handler_cancellation=True)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.UnixSite(runner, path).start()

        app = create_app(KEY)
        app.middlewares.append(tailscale.middleware(CONFIG))
        self.client = TestClient(TestServer(app))
        self.addAsyncCleanup(self.client.close)
        await self.client.server.start_server(access_log=None)

    async def raw(self, method, target, headers=""):
        reader, writer = await asyncio.open_connection(self.client.host, self.client.port)
        port = writer.get_extra_info("sockname")[1]
        try:
            writer.write(
                f"{method} {target} HTTP/1.1\r\nHost: {HOST}\r\n"
                f"{headers}Connection: close\r\n\r\n".encode()
            )
            await writer.drain()
            line = await asyncio.wait_for(reader.readline(), 2)
            return int(line.split()[1]), port
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_only_server_mints_only_phone_redeems(self):
        body = {
            "uses": 1,
            "newSessionExpireTime": (datetime.now(UTC) + timedelta(seconds=60)).isoformat(),
            "bidiGenerateContentSetup": SETUP,
        }
        async with self.client.post(TOKEN_PATH, headers={"Host": HOST}, json=body) as r:
            self.assertEqual(r.status, 401)
        async with self.client.post(TOKEN_PATH, headers=HEADERS, json=body) as r:
            self.assertEqual(r.status, 200)
            ticket = (await r.json())["name"]
        target = SOCKET_PATH + "?access_token=" + ticket
        headers = {"Host": HOST}
        with self.assertRaises(WSServerHandshakeError) as error:
            await self.client.ws_connect(target, headers=headers)
        self.assertEqual(error.exception.status, 403)

        self.reply = PHONE
        async with self.client.post(TOKEN_PATH, headers=HEADERS, json=body) as r:
            self.assertEqual(r.status, 403)
        async with self.client.ws_connect(target, headers=headers) as ws:
            await ws.send_json({"setup": SETUP})
            self.assertEqual(await receive(ws), {"setupComplete": {}})
        with self.assertRaises(WSServerHandshakeError) as error:
            await self.client.ws_connect(target, headers=headers)
        self.assertEqual(error.exception.status, 401)

    async def test_tcp_peer_and_pins(self):
        spoof = "Forwarded: for=100.64.0.2\r\nX-Forwarded-For: 100.64.0.2\r\n"
        status, port = await self.raw("POST", TOKEN_PATH, spoof)
        self.assertEqual(status, 401)
        self.assertEqual(self.lookups, [{"proto": "tcp", "addr": f"127.0.0.1:{port}"}])
        for change in ({"StableID": "other"}, {"Addresses": ["100.64.0.3/32"]}):
            self.reply = {"Node": SERVER["Node"] | change}
            self.assertEqual((await self.raw("POST", TOKEN_PATH, spoof))[0], 403)

        self.reply = PHONE
        # The bridge rejects a plain GET after the gate admits the native query shape.
        self.assertEqual(
            (await self.raw("GET", SOCKET.replace("auth_tokens/", "auth_tokens%2F")))[0], 400
        )
        for change in (
            {"StableID": "other"},
            {"Addresses": ["100.64.0.2/32"]},
            {"Addresses": PHONE["Node"]["Addresses"] + ["100.64.0.3/32"]},
            {"Tags": ["tag:other"]},
            {"Tags": ""},
        ):
            self.reply = PHONE | {"Node": PHONE["Node"] | change}
            self.assertEqual((await self.raw("GET", SOCKET, spoof))[0], 403)
        for profile in ({}, {"LoginName": "other"}):
            self.reply = PHONE | {"UserProfile": profile}
            self.assertEqual((await self.raw("GET", SOCKET, spoof))[0], 403)

    async def test_only_exact_native_requests_reach_whois(self):
        for method, target in (
            ("GET", TOKEN_PATH),
            ("POST", TOKEN_PATH + "?"),
            ("POST", TOKEN_PATH + "?key=x"),
            ("POST", "http://" + HOST + TOKEN_PATH),
            ("POST", "/v1beta/%61uth_tokens"),
            ("POST", SOCKET),
            ("GET", SOCKET_PATH),
            ("GET", SOCKET_PATH + "?access_token="),
            ("GET", SOCKET + "&access_token=x"),
            ("GET", SOCKET + "&"),
            ("GET", SOCKET + "%26x"),
            ("GET", SOCKET + "#fragment"),
            ("GET", SOCKET.replace("access_token", "%61ccess_token")),
        ):
            with self.subTest(method=method, target=target):
                self.assertEqual((await self.raw(method, target))[0], 403)
        for method, target in (("GET", SOCKET), ("POST", TOKEN_PATH)):
            for header in ("Origin: null", "Content-Encoding: gzip"):
                self.assertEqual((await self.raw(method, target, header + "\r\n"))[0], 403)
        # aiohttp rejects duplicate Host fields before middleware runs.
        with patch("aiohttp.web_protocol.server_logger.disabled", True):
            self.assertIn((await self.raw("POST", TOKEN_PATH, f"Host: {HOST}\r\n"))[0], (400, 403))
        async with self.client.post(TOKEN_PATH) as r:
            self.assertEqual(r.status, 403)
        self.assertEqual(self.lookups, [])

    async def test_only_loopback_peers_reach_whois(self):
        for peer in (None, ("100.64.0.2", 1234), ("127.0.0.1", 0), ("127.0.0.1", 65536)):
            transport = Mock()
            transport.get_extra_info.return_value = peer
            request = make_mocked_request("POST", TOKEN_PATH, {"Host": HOST}, transport=transport)
            response = await tailscale.middleware(CONFIG)(request, None)
            self.assertEqual(response.status, 403)
        self.assertEqual(self.lookups, [])

    async def test_whois_fails_closed(self):
        with patch.object(tailscale, "WHOIS_TIMEOUT", 0.1):
            for self.reply in (
                web.Response(status=302, headers={"Location": "/localapi/v0/whois"}),
                web.Response(text="invalid"),
                {},
                {"Node": None},
                asyncio.Event(),
            ):
                self.assertEqual((await self.raw("POST", TOKEN_PATH))[0], 403)
        self.assertEqual(len(self.lookups), 5)
        with patch.object(tailscale, "TAILSCALED", tailscale.TAILSCALED + ".missing"):
            self.assertEqual((await self.raw("POST", TOKEN_PATH))[0], 403)

    async def test_stalled_mint_body(self):
        headers = f"x-goog-api-key: {KEY}\r\nContent-Length: 42\r\n"
        with patch.object(tailscale, "MINT_TIMEOUT", 0.1):
            self.assertEqual((await self.raw("POST", TOKEN_PATH, headers))[0], 408)

    def test_bad_pins_prevent_startup(self):
        for change in (
            {"owner": None},
            {"server_id": "bad"},
            {"phone_id": CONFIG["server_id"]},
            {"host": "100.64.0.2:987"},
            {"host": "100.64.0.1:1234"},
            {"self": []},
            {"phone": CONFIG["self"]},
            {"phone": ["127.0.0.1"]},
            {"phone": ["100.64.0.2/32"]},
        ):
            with self.assertRaises(ValueError):
                tailscale.middleware(CONFIG | change)
