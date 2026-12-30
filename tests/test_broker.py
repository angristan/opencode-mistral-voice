"""Optional, offline broker smoke test with a private OpenCode --stdio process."""

import asyncio
import json
import os
import secrets
import shutil
import socket
import ssl
import tempfile
import unittest
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path

from aiohttp import ClientSession, encode_basic_auth, web
from aiohttp.test_utils import TestServer

from bridge.server import SOCKET_PATH, create_app
from tests.fixtures import SETUP, audio, mic, receive

BINARY = os.environ.get("TEST_OPENCODE")
SEED = "Le mot à retenir est solstice."


def scripted_model(prompts):
    async def chat(request):
        body = await request.json()
        prompts.append([m["content"] for m in body["messages"] if m["role"] == "user"])
        delta = {"role": "assistant", "content": "Solstice."}
        chunk = {"choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}]}
        return web.Response(
            content_type="text/event-stream",
            text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    return app


async def send_result(ws, call, result):
    item = {"id": call["id"], "name": call["name"], "response": {"result": result}}
    await ws.send_json({"toolResponse": {"functionResponses": [item]}})


async def final_caption(rtc, role, text, ts):
    from mistralai.extra.voice_agents import VoiceAgentTranscriptEvent

    event = VoiceAgentTranscriptEvent(id=f"{role}-{ts}", role=role, content=text, final=True, ts=ts)
    await rtc.emit("transcript", event)


@asynccontextmanager
async def private_opencode(home, base, key, ca_file=None, *, coding_url=None):
    folder = home / ".config" / "opencode"
    folder.mkdir(parents=True)
    (folder / "voice-bridge-key").write_text(key)
    (folder / "voice-bridge-url").write_text(base)
    settings = {
        "baseURL": "{file:~/.config/opencode/voice-bridge-url}",
        "apiKey": "{file:~/.config/opencode/voice-bridge-key}",
    }
    config = {"providers": {"google": {"models": {"gemini-3.8-live": {"settings": settings}}}}}
    if coding_url:
        config["providers"]["fixture"] = {
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": coding_url, "apiKey": "fixture"},
            "models": {"chat": {}},
        }
    (folder / "opencode.json").write_text(json.dumps(config))
    password = secrets.token_urlsafe(32)
    proc = await asyncio.create_subprocess_exec(
        BINARY,
        "serve",
        "--stdio",
        "--hostname",
        "127.0.0.1",
        "--port",
        "0",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        cwd=home,
        env={
            **({"NODE_EXTRA_CA_CERTS": str(ca_file)} if ca_file else {}),
            "HOME": str(home),
            "PATH": os.environ["PATH"],
            "XDG_RUNTIME_DIR": str(home),
            "OPENCODE_PASSWORD": password,
            "OPENCODE_TEST_HOME": str(home),
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
            "OPENCODE_DISABLE_CLAUDE_CODE": "1",
        },
    )
    try:
        info = json.loads(await asyncio.wait_for(proc.stdout.readline(), 10))
        auth = encode_basic_auth("opencode", password)
        async with ClientSession(base_url=info["url"], headers={"Authorization": auth}) as api:
            # Load the provider registry before voice discovery. Looking up
            # this nonexistent skill waits for plugin activation in 2.6.7 and 2.7.0.
            async with api.post("/api/session", json={"location": {"directory": str(folder)}}) as r:
                r.raise_for_status()
                sid = (await r.json())["data"]["id"]
            async with api.post(
                f"/api/experimental/session/{sid}/skill", json={"id": "nonexistent-probe-skill"}
            ) as r:
                assert (await r.json())["_tag"] == "SkillNotFoundError"
            yield api
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 5)
        except TimeoutError:
            proc.kill()
            await proc.wait()


@unittest.skipUnless(BINARY, "set TEST_OPENCODE to the stock executable in an offline sandbox")
class BrokerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.assertEqual({name for _, name in socket.if_nameindex()}, {"lo"})
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.key = secrets.token_urlsafe(32)

    async def coding_session(self, api):
        project = self.home / "example"
        project.mkdir()
        options = {
            "location": {"directory": str(project)},
            "title": "Voice handoff",
            "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
            "model": {"providerID": "fixture", "id": "chat"},
        }
        async with api.post("/api/session", json=options) as r:
            r.raise_for_status()
            session = (await r.json())["data"]
            self.assertEqual(session["permissions"], options["permissions"])
        sid = session["id"]
        # Leave it in the inbox until the phone's prompt starts the first turn.
        seed = {"text": SEED, "resume": False}
        async with api.post(f"/api/session/{sid}/synthetic", json=seed) as r:
            r.raise_for_status()
        return sid

    async def coding_reply(self, api, sid, text):
        async with api.post(f"/api/session/{sid}/prompt", json={"text": text}) as r:
            r.raise_for_status()
        async with api.post(f"/api/experimental/session/{sid}/wait") as r:
            r.raise_for_status()
        async with api.get(f"/api/session/{sid}/message") as r:
            r.raise_for_status()
            messages = (await r.json())["data"]
        self.assertEqual([m["text"] for m in messages if m["type"] == "user"], [text])
        (reply,) = [m for m in messages if m["type"] == "assistant"]
        self.assertEqual(reply.get("finish"), "stop")
        (part,) = reply["content"]
        self.assertEqual(part["type"], "text")
        return part["text"]

    @unittest.skipUnless(find_spec("mistralai"), "requires the Mistral SDK")
    async def test_natural_voice_handoff(self):
        from tests.provider import simulated_provider

        instructions = "# Role & Objective\n\n# Session So Far\nSynthetic context"
        setup = {**SETUP, "systemInstruction": {"parts": [{"text": instructions}]}}
        prompts = []
        async with (
            simulated_provider(echo=False) as provider,
            TestServer(
                create_app(self.key, backend=provider.backend, once=True, share_session=True)
            ) as server,
            TestServer(scripted_model(prompts)) as model,
            private_opencode(
                self.home,
                str(server.make_url("/v1beta")),
                self.key,
                coding_url=str(model.make_url("/v1")),
            ) as api,
        ):
            sid = await self.coding_session(api)
            transport = await self.ticket(api, server, setup)
            async with self.phone(transport, setup) as ws:
                self.assertIn("Synthetic context", provider.creates[0]["instructions"])
                self.assertNotIn("solstice", json.dumps(provider.creates).lower())
                rtc = provider.rtc
                for _ in range(2):
                    await ws.send_json(mic(b"\x00\x04" * 1600))
                    self.assertEqual(len(await rtc.microphone.get()), 9600)

                parts = ["Bonjour !", "Quel était le mot que je t’ai demandé de retenir ?"]
                # The standalone bridge forwards individual final captions.
                # Like iOS, use the whole spoken turn as the instruction.
                captions = []
                for i, text in enumerate(parts):
                    await final_caption(rtc, "user", text, i)
                    caption = (await receive(ws))["serverContent"]["inputTranscription"]
                    self.assertEqual(caption, {"text": text, "finished": True})
                    captions.append(caption["text"])
                task = asyncio.create_task(
                    rtc.functions["delegate"].invoke('{"text":"Ask for the word"}')
                )
                (call,) = (await receive(ws))["toolCall"]["functionCalls"]
                self.assertEqual(call["name"], "delegate")
                self.assertEqual(call["args"], {"text": parts[-1]})
                self.assertFalse(prompts)
                # Model the iOS VoiceHandoff JSON with a shortened header.
                body = {
                    "instruction": " ".join(captions),
                    "transcript_delta": ["user: " + text for text in captions],
                }
                prompt = "Voice delegation.\n" + json.dumps(body, ensure_ascii=False)
                answer = await self.coding_reply(api, sid, prompt)
                self.assertEqual(prompts, [[SEED, prompt]])
                self.assertEqual(answer, "Solstice.")
                await send_result(ws, call, f"[COMPLETE] {answer}")
                self.assertEqual(await task, "[COMPLETE] Solstice.")

                await final_caption(rtc, "assistant", answer, 2)
                await rtc.emit("audio", b"\x00\x08" * 960)
                self.assertEqual(
                    (await receive(ws))["serverContent"]["outputTranscription"],
                    {"text": answer, "finished": True},
                )
                self.assertEqual(audio(await receive(ws)), b"\x00\x08" * 480)
                self.assertTrue(provider.updates.empty())
            await provider.close_started.wait()
        self.assertEqual(provider.closes, ["test-room"])

    async def broker(self, server, ca_file=None):
        base = str(server.make_url("/v1beta"))
        async with private_opencode(self.home, base, self.key, ca_file) as api:
            async with api.get("/api/experimental/voice/models") as r:
                r.raise_for_status()
                models = (await r.json())["data"]["models"]
                self.assertEqual(
                    [m["model"] for m in models if m["available"]], ["gemini-3.8-live"]
                )
            return await self.ticket(api, server, SETUP, ca_file)

    async def ticket(self, api, server, setup, ca_file=None):
        session = dict(setup)
        model = session.pop("model").removeprefix("models/")
        payload = {"model": model, "transport": {"type": "websocket"}, "session": session}
        async with api.post("/api/experimental/voice/session", json=payload) as r:
            r.raise_for_status()
            transport = (await r.json())["data"]["transport"]
        expected = str(server.make_url(SOCKET_PATH).with_scheme("wss" if ca_file else "ws"))
        self.assertEqual(transport["url"], expected)
        self.assertEqual(transport["type"], "websocket")
        self.assertTrue(transport["token"].startswith("auth_tokens/"))
        return transport

    @asynccontextmanager
    async def phone(self, transport, setup, ca_file=None):
        async with (
            ClientSession() as phone,
            phone.ws_connect(
                transport["url"],
                params={"access_token": transport["token"]},
                ssl=ssl.create_default_context(cafile=ca_file) if ca_file else True,
            ) as ws,
        ):
            await ws.send_json({"setup": setup})
            self.assertEqual(await receive(ws), {"setupComplete": {}})
            yield ws

    async def loopback(self, ca_file=None, tls=None):
        server = TestServer(create_app(self.key))
        self.addAsyncCleanup(server.close)
        await server.start_server(ssl=tls)
        transport = await self.broker(server, ca_file)
        async with self.phone(transport, SETUP, ca_file) as ws:
            raw = b"\x00\x04" * 1600  # One 100 ms iOS capture packet at 16 kHz.
            await ws.send_json(mic(raw))
            result = audio(await receive(ws))
            self.assertEqual(len(result), 4800)
            self.assertEqual(result[-32:], raw[-32:])

    async def test_stock_broker_to_loopback_audio(self):
        async with asyncio.timeout(25):
            await self.loopback()

    @unittest.skipUnless(shutil.which("openssl"), "requires openssl to generate a temporary cert")
    async def test_https_broker_to_secure_websocket(self):
        async with asyncio.timeout(25):
            cert = self.home / "loopback.crt"
            private_key = self.home / "loopback.key"
            proc = await asyncio.create_subprocess_exec(
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-noenc",
                "-days",
                "1",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=IP:127.0.0.1",
                "-keyout",
                private_key,
                "-out",
                cert,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            self.assertEqual(await proc.wait(), 0)
            tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls.load_cert_chain(cert, private_key)
            private_key.unlink()
            await self.loopback(cert, tls)

    @unittest.skipUnless(find_spec("mistralai"), "requires the Mistral SDK")
    async def test_broker_to_sdk_with_simulated_phone_and_media(self):
        from tests.provider import simulated_provider

        async with simulated_provider() as provider:
            app = create_app(self.key, backend=provider.backend, share_session=True, once=True)
            async with TestServer(app) as server:
                transport = await self.broker(server)
                self.assertFalse(provider.creates)
                async with self.phone(transport, SETUP) as ws:
                    rtc = provider.rtc
                    # The phone sends 100 ms at a time. Distinct levels make
                    # dropped, duplicated or reordered 20 ms replies visible.
                    blocks = [bytes((0, level)) * 320 for level in range(1, 16)]
                    for start in range(0, len(blocks), 5):
                        await ws.send_json(mic(b"".join(blocks[start : start + 5])))
                    for block in blocks:
                        chunk = audio(await receive(ws))
                        self.assertEqual(len(chunk), 960)
                        self.assertEqual(chunk[-32:], block[-32:])
                    await final_caption(rtc, "user", "Lance les tests", 1)
                    task = asyncio.create_task(
                        rtc.functions["delegate"].invoke('{"text":"Run tests"}')
                    )
                    self.assertTrue((await receive(ws))["serverContent"]["interrupted"])
                    caption = (await receive(ws))["serverContent"]["inputTranscription"]
                    self.assertEqual(caption, {"text": "Lance les tests", "finished": True})
                    call = (await receive(ws))["toolCall"]["functionCalls"][0]
                    self.assertEqual(call["args"], {"text": caption["text"]})
                    reply = "[COMPLETE] Les tests passent."
                    await send_result(ws, call, reply)
                    self.assertEqual(await task, reply)
                    await ws.send_json(
                        {
                            "clientContent": {
                                "turns": [{"role": "user", "parts": [{"text": "Page fermée."}]}],
                                "turnComplete": False,
                            }
                        }
                    )
                    update = await provider.updates.get()
                    self.assertIn("Page fermée.", update["instructions"])
                    self.assertIn("Private test context", update["instructions"])
                await provider.close_started.wait()
            self.assertEqual(provider.closes, ["test-room"])
