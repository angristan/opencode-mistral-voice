"""Admission for the bridge behind Tailscale Serve's TCP forwarder."""

import asyncio
import hashlib
import re
from ipaddress import ip_address, ip_network

from aiohttp import ClientError, ClientSession, ClientTimeout, UnixConnector, web

from bridge.server import SOCKET_PATH, TOKEN_PATH

TAILSCALED = "/run/tailscale/tailscaled.sock"
WHOIS_TIMEOUT = 2
MINT_TIMEOUT = 5
TAILNET = (ip_network("100.64.0.0/10"), ip_network("fd7a:115c:a1e0::/48"))


def _prefixes(addresses):
    """Match the exact set of host prefixes returned by WhoIs."""
    if not isinstance(addresses, list) or not addresses:
        raise ValueError
    prefixes = set()
    for value in addresses:
        ip = ip_address(value)
        if str(ip) != value or "%" in value or not any(ip in net for net in TAILNET):
            raise ValueError
        prefixes.add(f"{ip}/{ip.max_prefixlen}")
    if len(prefixes) != len(addresses):
        raise ValueError
    return prefixes


def _digest(value):
    if not isinstance(value, str) or not value:
        raise ValueError
    return hashlib.sha256(value.encode()).hexdigest()


async def _verified(request, node_id, prefixes, owner=None):
    # Serve registers the original peer against this TCP connection for its
    # lifetime. Never substitute request headers or cache by loopback port.
    transport = request.transport
    peer = transport.get_extra_info("peername") if transport else None
    if (
        not isinstance(peer, tuple)
        or len(peer) != 2
        or peer[0] != "127.0.0.1"
        or not isinstance(peer[1], int)
        or not 1 <= peer[1] <= 65535
    ):
        return False

    try:
        async with (
            ClientSession(
                connector=UnixConnector(path=TAILSCALED),
                timeout=ClientTimeout(total=WHOIS_TIMEOUT),
                trust_env=False,
            ) as client,
            client.get(
                "http://local-tailscaled.sock/localapi/v0/whois",
                params={"proto": "tcp", "addr": f"{peer[0]}:{peer[1]}"},
                allow_redirects=False,
            ) as response,
        ):
            if response.status != 200:
                return False
            record = await response.json(content_type=None)
        node = record["Node"]
        addresses = node["Addresses"]
        if (
            _digest(node["StableID"]) != node_id
            or not isinstance(addresses, list)
            or len(addresses) != len(prefixes)
            or set(addresses) != prefixes
        ):
            return False
        return owner is None or (
            node.get("Tags") in (None, []) and _digest(record["UserProfile"]["LoginName"]) == owner
        )
    except (ClientError, OSError, ValueError, TypeError, KeyError, RecursionError):
        return False


def _reject(status=403):
    response = web.Response(status=status)
    response.force_close()
    return response


def middleware(config: dict):
    """Validate and snapshot the pins before accepting any connections."""
    try:
        host = config["host"]
        server_id, phone_id, owner = (config[k] for k in ("server_id", "phone_id", "owner"))
        server = _prefixes(config["self"])
        phone = _prefixes(config["phone"])
        if (
            not all(re.fullmatch("[0-9a-f]{64}", pin) for pin in (server_id, phone_id, owner))
            or server_id == phone_id
            or server & phone
            or host not in {f"{ip}:987" for ip in config["self"] if "." in ip}
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("Invalid voice gate configuration") from None

    @web.middleware
    async def gate(request, handler):
        if (
            request.headers.getall("Host", []) != [host]
            or "Origin" in request.headers
            or "Content-Encoding" in request.headers
        ):
            return _reject()

        if request.method == "POST" and request.raw_path == TOKEN_PATH:
            if not await _verified(request, server_id, server):
                return _reject()
            try:
                async with asyncio.timeout(MINT_TIMEOUT):
                    return await handler(request)
            except TimeoutError:
                return _reject(408)

        # The server uses token_urlsafe(32). Accept both URL encodings of
        # its slash, but no extra parameters, path aliases or empty values.
        path, _, query = request.raw_path.partition("?")
        if (
            request.method == "GET"
            and path == SOCKET_PATH
            and not request.can_read_body
            and re.fullmatch(r"access_token=auth_tokens(?:/|%2[Ff])[A-Za-z0-9_-]{43}", query)
            and await _verified(request, phone_id, phone, owner)
        ):
            return await handler(request)
        return _reject()

    return gate
