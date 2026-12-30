# Mistral Voice Agents for OpenCode iOS

Use the **Call** button in the stock OpenCode iOS app to talk to a
[Mistral Voice Agent](https://docs.mistral.ai/studio/audio/voice-agents/configuration).
Ask a question about a project, let the attached OpenCode session do the work,
and hear its reply. Your coding model stays the same.

This experimental bridge implements the subset of the Gemini Live protocol
that OpenCode uses. The app still says **Gemini Live**. With the override
below, the bridge sends the audio to Mistral. No Google API key or modified
iOS build is required.

```text
OpenCode server ── ticket request ──► bridge ◄── WebRTC ──► Mistral
       ▲                                ▲
       │ coding request and reply       │ WebSocket: audio, captions, tools
       ▼                                ▼
 OpenCode iOS ◄─────────────────────────┘
```

The phone decides which chat receives a request. The bridge translates
`delegate` and `end_voice_session` calls and sends them back to iOS.
The coding session keeps its existing permissions. Hanging up does not
cancel work the session has already accepted.

## Try it locally

Use Linux with Python 3.14 and [uv](https://docs.astral.sh/uv/). Run from
the repository root. Start with the offline tests and an echo server:

```sh
uv sync --no-install-project --python 3.14
source .venv/bin/activate
python -m unittest -v test_bridge test_spoken_request
export VOICE_BRIDGE_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
python -m bridge
```

The tests simulate the phone and verify the audio round trip. The server
listens on `127.0.0.1:8765` and plays incoming audio back to the client.
It needs no microphone or Mistral account. Stop it with Ctrl+C.

For live calls, install the `live` extra and supply `MISTRAL_API_KEY` from
your secret manager in the bridge process. Keep `VOICE_BRIDGE_KEY` separate.
Use a random key of at least 32 printable ASCII characters without spaces.

```sh
uv sync --no-install-project --extra live
python -m bridge --live
```

| Command | What the bridge sends to Mistral |
| --- | --- |
| `python -m bridge` | Nothing. Audio stays on the echo path. |
| `python -m bridge --live` | Microphone audio and a generic prompt. No chat context or tools. |
| `python -m bridge --live --share-session` | Audio, instructions, recent chat and voice context, tool definitions, screen or page text updates, and coding replies supplied by iOS. |

**Before enabling sharing**, choose a disposable chat with limited permissions.
Spoken requests can be misheard, and the coding agent can act on them.
Avoid exposing secrets on screen. The bridge does not save recordings or
transcripts. The app, coding session and provider can retain conversation data.

Standalone live mode allows one room creation attempt per process. Restart
manually for the next call. If creation or closure is uncertain, check
[Mistral sessions](https://docs.mistral.ai/studio/audio/voice-agents/sessions)
first. There is no default call timer. `--seconds 120` sets an optional
two-minute limit. For repeated calls, see [the Linux service](SERVICE.md).

## Connect the iPhone

1. Put a private endpoint in front of the loopback server. Both OpenCode and
   the phone must reach the same host and port. The phone's `localhost` is
   the phone itself. For the standalone bridge, use HTTPS with WebSocket
   upgrades and a certificate trusted by both clients. Restrict token creation
   (`POST /v1beta/auth_tokens`) to the server and `/ws/` upgrades to the phone.
   Disable request logging: the WebSocket query contains a single-use ticket.
   The standalone listener does not identify devices.
2. On the OpenCode server, store just the bridge key in a file readable only by
   the server account. Merge this example into
   [`~/.config/opencode/opencode.json`](https://opencode.ai/docs/config).
   Replace the placeholder host. **Never put the Mistral key here.**
   Authenticated OpenCode clients can read resolved model settings in 2.7.0.
   A connected Google API key can take precedence and be sent to the configured
   endpoint. Use a server without a Google API key or Google API key environment
   variable. The override applies to everyone using this voice model on the server.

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

3. In iOS, open **Settings → Voice**, enable voice, and choose **Gemini Live**
   under **Voice Provider**. Open a chat and tap **Call**. Check echo first,
   then restart the bridge in your chosen live mode. With `--share-session`,
   try asking what the project does. Check the chat for the delegated message.
   Hang up before switching chats: a session change can reach the bridge late.

## How it works

- [OpenCode requests a ticket](https://github.com/anomalyco/opencode/blob/0bca64a044e2313bc4120aabb9b7eef995dcee1c/packages/ai/src/experimental/realtime.ts#L115-L146)
  for a specific setup. Each ticket expires within 60 seconds and can open one
  WebSocket. Expiry does not end an established call.
- [The adapter](voice.py) converts mono PCM16 from 16 to 48 kHz on input and
  from 48 to 24 kHz on output. It forwards final captions, handles interruptions
  and asks the voice agent to delegate before speaking.
- [The Mistral session](mistral_voice.py) uses Mistral Small, Voxtral realtime
  transcription with automatic language detection and the Marie voice.
  The Gemini voice picker has no effect. Speech detection uses a start threshold
  of 0.75 to reduce false interruptions. Quiet speech can be harder to detect.
- [iOS handles delegation](https://github.com/anomalyco/opencode-mobile/blob/568380889b96adcb90c9a011e9e9a617b3bde3e4/ios/OpenCode/Voice/VoiceFeature%2BDelegation.swift#L5-L99).
  A delayed answer may appear in the chat after the voice agent stops waiting.
  Check before repeating a request. Context updates exceeding the 15 KiB RPC
  budget are skipped and long tool results are truncated.

## Tests and compatibility

The bridge targets the experimental voice endpoints in OpenCode 2.7.0.
Changes to the [iOS client](https://github.com/anomalyco/opencode-mobile/blob/568380889b96adcb90c9a011e9e9a617b3bde3e4/ios/OpenCode/Voice/GeminiLiveClient.swift),
stock instructions or Mistral SDK can break compatibility. The standalone
SDK path still uses the deprecated session DELETE endpoint. The Linux service
uses the provider's close endpoint and verifies the result.

Run `python -B -m unittest -v` to discover all tests. SDK tests use the `live`
extra with simulated media and a local provider. For the optional broker tests,
run inside an isolated Linux environment with only loopback, OpenSSL and
`TEST_OPENCODE` set to the absolute path of the stock OpenCode executable.
They start a temporary server with synthetic credentials and a scripted coding
model. Check the skip count. No tests require live API credentials.
