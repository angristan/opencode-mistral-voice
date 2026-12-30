# Repeated calls with systemd and Tailscale

The service accepts one call at a time and always shares the [iOS session context](README.md#delegation).
You supply the systemd units, network policy and credentials.

## Socket activation

Run each command as a separate unprivileged user from the read-only repository
root. Install the base dependencies for the gateway and the `live` extra for
the worker. The guardian uses only the Python standard library.

| Command | ListenStream | Access |
| --- | --- | --- |
| `python -B -m gateway` | `127.0.0.1:988` | Tailscale LocalAPI, both Unix sockets, `bridge` and `device` credentials |
| `python -B -m worker` | `/run/opencode-voice/media.sock` | DNS and public LiveKit signaling and media |
| `python -B -m guardian` | `/run/opencode-voice/guardian.sock` | HTTPS to `api.mistral.ai`, `mistral` credential, persistent state |

Use `Accept=no` for the gateway. For each Unix socket, use `Accept=yes` and
a matching service template with `StandardInput=socket`. Restrict both sockets
to the gateway, for example with `SocketMode=0660` and a gateway-only group.

The gateway passes one connected guardian stream to the worker via `SCM_RIGHTS`.
Block worker access to local services, private networks, the Tailscale socket,
guardian state and credentials. Allow DNS only through your chosen resolver.

Use `LoadCredential=` for all three credentials. `bridge` holds the
[OpenCode bridge key](README.md#connect-the-iphone), `mistral` holds the provider
key, and `device` holds the JSON object below. Disable debug and request logs.

## Phone access

Forward Tailscale TCP port 987 to `tcp://127.0.0.1:988`. Restrict the port to
the server and phone. Use `http://<server-tailscale-ipv4>:987/v1beta` as
`baseURL` only on this encrypted route. An HTTP proxy breaks the gateway's
[WhoIs check](bridge/tailscale.py) for the original peer.

Build `device` from verified tailnet records. See the [test fixture](tests/test_tailscale.py)
for an example. Hash each string as UTF-8 without a trailing newline and
use lowercase hexadecimal digests.

| Field | Value |
| --- | --- |
| `host` | Server Tailscale IPv4 followed by `:987` |
| `self`, `phone` | Each device's full array of canonical Tailscale IPs without prefix lengths |
| `server_id`, `phone_id` | SHA-256 of each device's stable node ID |
| `owner` | SHA-256 of the phone owner's exact `LoginName` |

Only the server can mint tickets. Only the enrolled, untagged phone can redeem
them. Verify direct loopback requests return 403 and other devices cannot call.

## Diagnostics and recovery

The gateway requires 100 ms of microphone activity and a final caption less
than ten seconds old. It forwards up to 4 KiB of UTF-8 and rejects longer
turns. These checks cannot identify the speaker.

With `NotifyAccess=main`, `systemctl show voice-gateway -p StatusText` shows
attempts, rejections, sends, matching replies and playback interruptions for
the latest call. Attempts can be missed under load. Replies include errors
and cancellations. Check the chat to confirm execution.

Set `StateDirectory=opencode-voice` and `StateDirectoryMode=0700` on the
guardian. It creates `$STATE_DIRECTORY/active` before requesting a room.
It calls the close endpoint and checks for `ended` and zero participants
before clearing the marker. The standalone SDK still uses the deprecated DELETE endpoint.

If the marker persists after hangup, stop ingress, socket units and all
instances. [Check Mistral](https://docs.mistral.ai/studio/audio/voice-agents/sessions)
and close any orphaned room. Remove the marker only after confirming no room
is active, even if the token has expired. Restart the sockets and ingress.
