"""Bind one delegation to the audio and final captions of the current turn."""

import audioop

from .protocol import CAPTION_TTL, INPUT_RATE

MAX_QUESTION_BYTES = 4 * 1024
MIN_VOICED_BYTES = INPUT_RATE * 2 // 10  # 100 ms of mono PCM16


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
        if not self._spent and audioop.rms(pcm, 2) >= 80:
            self._voiced_bytes += len(pcm)

    def observe(self, content, *, now):
        """Consume one serverContent frame, including turns hidden from the phone."""
        if not isinstance(content, dict) or len(content) != 1:
            self._reject("invalid_event")
        match content:
            case {"turnComplete": True}:
                self.end_turn()
            case {"interrupted": True}:
                # A final caption can interrupt playback. Keep only the overlapping audio.
                start = self._playback_start
                overlap = self._voiced_bytes - start if start is not None else 0
                self.end_turn()
                self._voiced_bytes = overlap
            case {"inputTranscription": {"text": text, "finished": True} as caption} if (
                len(caption) == 2
            ):
                self.final_segment(text, now=now)
            case {"modelTurn": _}:
                self.playback_started()
            case {"outputTranscription": _}:
                pass
            case _:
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
        self.expires_at = now + CAPTION_TTL

    def take(self, last_segment, *, now):
        """Accept the whole question once. Never extract a suffix from a longer request."""
        if self._spent:
            raise Rejected("already_attempted")
        self._spent = True
        parts, self._parts = self._parts, []
        if not parts or self._voiced_bytes < MIN_VOICED_BYTES:
            raise Rejected("insufficient_speech")
        if now >= self.expires_at:
            raise Rejected("expired")
        if last_segment != parts[-1]:
            raise Rejected("segment_mismatch")
        return " ".join(parts)
