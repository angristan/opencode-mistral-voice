# Mistral Voice Agents for OpenCode iOS

Talk to your coding session with the **Call** button in OpenCode iOS.
The app still shows **Gemini Live**. This bridge speaks its WebSocket
protocol and sends audio to [Mistral](https://docs.mistral.ai/studio/audio/voice-agents/configuration).
Your coding model and the iOS app stay unchanged.

Tested with OpenCode 2.7.0. The voice API is experimental.

## Run locally

On Linux with [uv](https://docs.astral.sh/uv/), start in echo mode:

```sh
uv sync --python 3.14
source .venv/bin/activate
export VOICE_BRIDGE_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
python -m bridge
```

The server listens on `127.0.0.1:8765` and plays back what the phone sends.
No provider account is needed. To test without a phone, run `python -m unittest`.

For live calls, stop the server, run `uv sync --extra live` and supply
`MISTRAL_API_KEY` through your secret manager. Keep it separate from the bridge key.

| Command | What Mistral receives |
| --- | --- |
| `python -m bridge --live` | Microphone audio and a generic prompt |
| `python -m bridge --live --share-session` | Also the app's instructions, recent chat and call history, screen and page text, tools and coding replies |

Each live process allows one call attempt. Restart it for the next call.
If setup or cleanup failed, [check for an open room](https://docs.mistral.ai/studio/audio/voice-agents/sessions)
first. Calls have no local time limit unless you pass `--seconds N`.
For repeated calls, see [the systemd and Tailscale setup](SERVICE.md).

## Connect the iPhone

1. Put a private HTTPS endpoint in front of the loopback server. OpenCode and
   the phone must reach the same host and port and trust its certificate.
   Allow only the server to `POST /v1beta/auth_tokens` and only the phone to
   upgrade `/ws/` to a WebSocket. Disable request logs: URLs contain tickets.
   The standalone bridge doesn't check device identity.
2. On the OpenCode server, save `VOICE_BRIDGE_KEY` in
   `~/.config/opencode/voice-bridge-key` with mode `0600`. Merge the following
   into [`~/.config/opencode/opencode.json`](https://opencode.ai/docs/config),
   replacing the example host. This affects everyone using Gemini Live on that server.

   **Keep the Mistral key out of OpenCode's voice settings.** Authenticated
   clients can read the resolved key. A Google API key from a connected account
   or environment variable can take precedence and go to the bridge. Only use
   this override on a server without one.

   ```json
   {
     "providers": {
       "google": {
         "models": {
           "gemini-3.8-live": {
             "settings": {
               "baseURL": "https://voice.example.invalid/v1beta",
               "apiKey": "{file:~/.config/opencode/voice-bridge-key}"
             }
           }
         }
       }
     }
   }
   ```

3. In **Settings → Voice**, enable voice and select **Gemini Live**. Open a chat
   and tap **Call**. Check echo first, then try live mode. The bridge uses
   Mistral's Marie voice regardless of the app's voice picker.

## Delegation

With `--share-session`, [iOS sends spoken requests to the attached chat](https://github.com/anomalyco/opencode-mobile/blob/568380889b96adcb90c9a011e9e9a617b3bde3e4/ios/OpenCode/Voice/VoiceFeature%2BDelegation.swift#L5-L99).
Start in a chat with limited permissions. Speech recognition can make mistakes,
and the agent can act on what it hears. Hang up before switching chats.

A timeout or hangup leaves accepted work running. Check the chat before
repeating a request. The bridge skips context updates over 15 KiB and truncates
long replies. It saves no recordings or transcripts. The app, provider and
coding session can retain them.

## Tests

Run `python -m unittest -v` from the repository root. Tests use synthetic audio
and local services. Install the `live` extra for SDK tests. The optional
[broker tests](tests/test_broker.py) require an isolated Linux environment
with only loopback, OpenSSL and `TEST_OPENCODE` pointing to the stock executable.
