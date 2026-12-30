"""Bind one delegation to the audio and final captions of the current turn."""

import audioop

MAX_QUESTION_BYTES = 4 * 1024


class Rejected(Exception):
    """A fixed reason code, never the received words."""


class SpokenRequest:
    """Hold only the current turn until one transcript-bound delegation attempt."""

    def __init__(self):
        self._spent = False
        self.end_turn()

    def end_turn(self):
        """Call on turnComplete or interrupted, even if assistant captions were hidden."""
        self._parts = []
        self._question_bytes = 0
        self._voiced_bytes = 0
        self._playback_start = None
        self.expires_at = 0.0

    def playback_started(self):
        if self._playback_start is None:
            self._playback_start = self._voiced_bytes

    def microphone(self, pcm):
        # 48 kHz mono signed 16-bit PCM, already validated by the gateway.
        if not self._spent and audioop.rms(pcm, 2) >= 80:
            self._voiced_bytes += len(pcm)

    def observe(self, content, *, now):
        """Consume one serverContent frame, including turns hidden from the phone."""
        if isinstance(content, dict) and len(content) == 1:
            match content:
                case {"turnComplete": True}:
                    self.end_turn()
                    return
                case {"interrupted": True}:
                    # The first transcript can already be final when it interrupts
                    # playback. Keep only the microphone activity during playback.
                    start = self._playback_start
                    overlap = self._voiced_bytes - start if start is not None else 0
                    self.end_turn()
                    self._voiced_bytes = overlap
                    return
                case {"inputTranscription": {"text": text, "finished": True} as caption} if (
                    len(caption) == 2
                ):
                    self.final_segment(text, now=now)
                    return
                case {"modelTurn": _}:
                    self.playback_started()
                    return
                case {"outputTranscription": _}:
                    return
        self._reject("invalid_event")

    def _reject(self, reason):
        self._spent = True
        self.end_turn()
        raise Rejected(reason) from None

    def final_segment(self, text, *, now):
        if self._spent:
            return
        if not self._voiced_bytes:
            self._reject("no_audio")
        if not isinstance(text, str) or not text.strip():
            self._reject("invalid_segment")
        try:
            self._question_bytes += len(text.encode("utf-8"))
        except UnicodeEncodeError:
            self._reject("invalid_segment")
        if self._parts:
            self._question_bytes += 1  # Space between final captions.
        if self._question_bytes > MAX_QUESTION_BYTES:
            self._reject("invalid_segment")
        self._parts.append(text)
        # Match the worker's freshness check on the latest final segment.
        self.expires_at = now + 10

    def take(self, last_segment, *, now):
        """Accept the whole question once. Never extract a suffix from a longer request."""
        if self._spent:
            raise Rejected("already_attempted")
        self._spent = True
        parts, self._parts = self._parts, []
        if not parts or self._voiced_bytes < 9600:  # 100 ms of voiced audio
            raise Rejected("insufficient_speech")
        if now >= self.expires_at:
            raise Rejected("expired")
        if last_segment != parts[-1]:
            raise Rejected("segment_mismatch")
        return " ".join(parts)
