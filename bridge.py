"""Gemini Live protocol adapter for OpenCode iOS. The default echo path never loads Mistral."""

import argparse
import asyncio
import hmac
import logging
import os
import secrets
from datetime import UTC, datetime

from aiohttp import WSMsgType, web

from voice import Call, CallExpired, ProtocolError, SessionChanged, echo, parse_setup, read_frame

TOKEN_PATH = "/v1beta/auth_tokens"
SOCKET_PATH = (
    "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained"
)
MAX_MESSAGE = 256 * 1024
log = logging.getLogger("voice-bridge")


def create_app(key, backend=echo, *, share_session=False, seconds=None, once=False, worker=None):
    """Serve the two provider endpoints contacted by OpenCode and the phone."""
    if not key.isascii() or not key.isprintable() or " " in key or len(key) < 32:
        raise ValueError("Set VOICE_BRIDGE_KEY to a separate random secret (32+ ASCII characters).")
    if seconds is not None and seconds <= 0:
        raise ValueError("The optional call duration must be positive.")
    if worker is not None and (not share_session or seconds is not None or backend is not echo):
        raise ValueError("An external worker owns the shared session lifecycle.")

    # A token authorizes exactly the setup OpenCode submitted. Keep unused
    # setups in memory only, even when iOS abandons a call before connecting.
    tickets = {}
    busy = False
    spent = False
    app = web.Application(client_max_size=MAX_MESSAGE)

    async def mint(request):
        supplied = request.headers.get("x-goog-api-key", "")
        if not hmac.compare_digest(supplied.encode(), key.encode()):
            raise web.HTTPUnauthorized()
        try:
            body = await request.json()
            if type(body["uses"]) is not int or body["uses"] != 1:
                raise ProtocolError
            expires = datetime.fromisoformat(body["newSessionExpireTime"])
            if "expireTime" in body:
                expires = min(expires, datetime.fromisoformat(body["expireTime"]))
            ttl = min(60, (expires - datetime.now(UTC)).total_seconds())
            if ttl <= 0:
                raise ProtocolError
            setup = body["bidiGenerateContentSetup"]
            _, tools = parse_setup(setup)
            if worker is not None and set(tools) != {"delegate", "end_voice_session"}:
                raise ProtocolError
        except (ValueError, KeyError, TypeError, RecursionError, ProtocolError):
            raise web.HTTPBadRequest(text="Invalid OpenCode voice setup") from None

        if busy or spent or len(tickets) >= 8:
            raise web.HTTPTooManyRequests()
        token = "auth_tokens/" + secrets.token_urlsafe(32)
        loop = asyncio.get_running_loop()
        tickets[token] = (loop.time() + ttl, setup)
        loop.call_later(ttl, tickets.pop, token, None)
        return web.json_response({"name": token}, headers={"Cache-Control": "no-store"})

    async def socket(request):
        nonlocal busy, spent
        ws = web.WebSocketResponse(max_msg_size=MAX_MESSAGE, heartbeat=15, compress=False)
        if not ws.can_prepare(request).ok:
            raise web.HTTPBadRequest()
        ticket = tickets.pop(request.query.get("access_token"), None)
        if ticket is None or ticket[0] <= asyncio.get_running_loop().time():
            raise web.HTTPUnauthorized()
        if busy or spent:
            raise web.HTTPTooManyRequests()
        busy = True
        try:
            await ws.prepare(request)
            try:
                async with asyncio.timeout(5):
                    frame = await ws.receive()
                if frame.type not in (WSMsgType.TEXT, WSMsgType.BINARY):
                    return ws
                if read_frame(frame) != {"setup": ticket[1]}:
                    raise ProtocolError
                if worker is not None:
                    tickets.clear()
                    spent = once
                    await worker(ws, ticket[1])
                    return ws
                call = Call(ticket[1], share_session=share_session)
                # Reconnects or a second already-issued ticket must never
                # allocate a second paid room in standalone live mode.
                spent = once
                if spent:
                    tickets.clear()
                await call.run(ws, backend, seconds)
            except SessionChanged:
                await fail(ws, "Call ended because the attached session changed.", 1000)
            except ProtocolError:
                await fail(ws, "Unsupported voice message.", 1008)
            except CallExpired:
                await fail(ws, "Call time limit reached.", 1000)
            except TimeoutError:
                await fail(ws, "Voice setup timed out.", 1011)
            except Exception as exc:  # noqa: BLE001 -- redact third-party errors at the socket boundary
                # Exceptions from providers can include request bodies or URLs.
                log.warning("Call failed (%s)", type(exc).__name__)
                await fail(ws, "Voice bridge could not continue the call.", 1011)
            finally:
                await ws.close()
            return ws
        finally:
            busy = False

    app.router.add_post(TOKEN_PATH, mint)
    app.router.add_get(SOCKET_PATH, socket, allow_head=False)
    return app


async def fail(ws, message, code):
    if ws.closed:
        return
    try:
        await ws.send_json({"error": {"message": message}})
        await ws.close(code=code)
    except ConnectionError:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--live", action="store_true", help="Allow one billable Mistral room.")
    parser.add_argument(
        "--share-session",
        action="store_true",
        help="Send OpenCode session context to Mistral and enable iOS delegation.",
    )
    parser.add_argument("--seconds", type=int, help="Optional call duration limit in seconds.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Use a valid port.")
    if args.share_session and not args.live:
        parser.error("Delegation requires --live")
    key = os.environ.get("VOICE_BRIDGE_KEY", "")
    backend = echo
    if args.live:
        from mistral_voice import live_backend

        if os.environ.get("MISTRAL_DEBUG"):
            parser.error("Unset MISTRAL_DEBUG to keep voice data out of debug logs.")
        api_key = os.environ.get("MISTRAL_API_KEY", "")
        if not api_key or api_key == key:
            parser.error("Live mode needs a separate MISTRAL_API_KEY.")
        backend = live_backend(api_key)
    try:
        app = create_app(
            key,
            backend,
            share_session=args.share_session,
            seconds=args.seconds,
            once=args.live,
        )
    except ValueError as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.CRITICAL)
    log.setLevel(logging.INFO)
    log.info(
        "Mode: %s. Session sharing: %s. Local call limit: %s.",
        "Mistral (one attempt)" if args.live else "echo",
        args.share_session,
        f"{args.seconds}s" if args.seconds is not None else "none",
    )
    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
