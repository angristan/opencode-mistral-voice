# Repeated calls on Linux

The service supports one call at a time and always shares the iOS session
context with Mistral. It uses systemd socket activation, Unix file descriptor
passing and Tailscale Serve. These are integration requirements for operators
writing their own units. Host configuration and enrollment are site-specific.

## Processes and sockets

Run each role as a separate, unprivileged user. Use a read-only source tree
and a Python environment with the dependencies in [pyproject.toml](pyproject.toml).
Set the working directory to the source root. Only the media worker needs the
`live` extra. Keep credentials, state and logs outside the source tree.

| Entry point | Socket activation | Required access |
| --- | --- | --- |
| `python -B -m gateway` | One listening socket, `ListenStream=127.0.0.1:988`, `Accept=no` | `bridge` and `device` systemd credentials, Tailscale LocalAPI, both worker sockets |
| `python -B -m worker` | `/run/opencode-voice/media.sock`, `Accept=yes`, `StandardInput=socket` | Public LiveKit signaling and WebRTC media, DNS, a connected guardian stream received from the gateway |
| `python -B -m guardian` | `/run/opencode-voice/guardian.sock`, `Accept=yes`, `StandardInput=socket` | `mistral` systemd credential, `StateDirectory=opencode-voice`, `StateDirectoryMode=0700`, HTTPS to `api.mistral.ai` |

Use matching service templates for the two `Accept=yes` sockets. Permit only
the gateway account to connect to them, for example with root-owned sockets,
a gateway-only group and `SocketMode=0660`. Restrict worker access to local
services and private networks. The worker receives a connected stream via
`SCM_RIGHTS` and a short-lived participant grant. It should have no access
to the Mistral API key, guardian state or Tailscale socket. Enforce these
boundaries with OS permissions and network policy.

Pass credentials with `LoadCredential=`. `bridge` contains the random key
used in the [OpenCode model settings](README.md#connect-the-iphone), and
`mistral` contains the provider API key. Keep debug and request logs disabled.

## Phone admission

Use Tailscale **TCP** forwarding from port 987 to `tcp://127.0.0.1:988`.
The gateway requires that the local Tailscale daemon can resolve the original
peer of each forwarded connection via WhoIs. An HTTP reverse proxy changes
this relationship. Restrict access to this port to the server and phone.
Use `http://<server-tailscale-ipv4>:987/v1beta` as the model's `baseURL`
only inside that encrypted tailnet route. Do not expose it on a LAN or the
public internet.

The `device` credential is a JSON object. Build it from verified tailnet
records, independently checking the expected devices and phone owner:

| Field | Value |
| --- | --- |
| `host` | Server Tailscale IPv4 followed by `:987` |
| `self`, `phone` | Arrays of all canonical Tailscale IP addresses for each device, without prefix lengths |
| `server_id`, `phone_id` | Lowercase hex SHA-256 of each device's stable node ID |
| `owner` | Lowercase hex SHA-256 of the phone owner's exact `LoginName` |

Hash UTF-8 bytes without a trailing newline. See the [synthetic fixture](test_gate.py)
for the shape. Keep the file private. The [gate](gate.py) permits the server
to mint tickets and the untagged phone to redeem them. Verify that direct
loopback requests return 403 and that other devices cannot start calls.

## Handoffs and recovery

The [gateway](gateway.py) checks for at least 100 ms of microphone activity
and a final transcript less than ten seconds old. It forwards the complete
spoken turn up to 4 KiB of UTF-8. These checks cannot identify the speaker
or guarantee that speech recognition was correct.

With `NotifyAccess=main`, `systemctl show voice-gateway -p StatusText`
reports counts for the current or last call: delegation attempts, gateway
rejections, WebSocket sends, matching replies and playback interruptions.
Attempts are best effort under load. Replies include errors and cancellations.
Confirm actual execution in the chat.

The [guardian](guardian.py) creates `$STATE_DIRECTORY/active` before requesting
a room. It releases that reservation only after a successful close and a
follow-up GET showing `ended` and zero participants. A crash, ambiguous
provider error or oversized response can leave the marker in place.

If calls stay blocked, stop ingress, socket units and all active instances.
Check [Mistral's session records](https://docs.mistral.ai/studio/audio/voice-agents/sessions)
and close any orphaned room. Remove the marker only after verifying that no
room remains active. Restart the sockets and ingress. Elapsed time and token
expiry alone cannot establish closure.
