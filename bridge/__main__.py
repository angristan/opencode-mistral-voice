"""Run the OpenCode voice bridge on loopback. Defaults to audio echo."""

import argparse
import logging
import os

from aiohttp import web

from .call import echo
from .server import create_app, log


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
        from .mistral import live_backend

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
