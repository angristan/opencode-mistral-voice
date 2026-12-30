"""Synthetic turn boundaries and transcript checks for delegated requests."""

import asyncio
import unittest
from types import SimpleNamespace

from bridge.call import Call
from bridge.spoken_request import MAX_QUESTION_BYTES, Rejected, SpokenRequest

QUESTION = "Quel est le mot de test ?"
SPEECH = b"\x00\x03" * 1600


class SpokenRequestTests(unittest.TestCase):
    def setUp(self):
        self.gate = SpokenRequest()

    def test_completed_greeting_does_not_change_question_or_expiry(self):
        self.gate.microphone(SPEECH)
        self.gate.final_segment("Bonjour", now=1)
        self.gate.end_turn()
        self.gate.microphone(SPEECH)
        self.gate.final_segment("Quel est le", now=20)
        self.gate.final_segment("mot de test ?", now=21)
        self.assertEqual(self.gate.take("mot de test ?", now=22), QUESTION)
        self.assertEqual(self.gate.expires_at, 31)

    def test_whole_turn_includes_greeting_and_follow_up(self):
        parts = ["Bonjour !", "Euh…", "dis-moi,", QUESTION, "Et", "épelle-le", "s’il te plaît."]
        self.gate.microphone(SPEECH)
        for part in parts:
            self.gate.final_segment(part, now=1)
        self.assertEqual(self.gate.take(parts[-1], now=2), " ".join(parts))

    def test_prior_audio_cannot_authorize_new_text(self):
        self.gate.microphone(SPEECH)
        self.gate.final_segment(QUESTION, now=1)
        self.gate.end_turn()
        self.gate.microphone(bytes(len(SPEECH)))
        with self.assertRaisesRegex(Rejected, "no_audio"):
            self.gate.final_segment(QUESTION, now=2)

    def test_cannot_join_segments_across_turns(self):
        self.gate.microphone(SPEECH)
        self.gate.final_segment("Quel est le", now=1)
        self.gate.end_turn()
        self.gate.microphone(SPEECH)
        self.gate.final_segment("mot de test ?", now=2)
        self.assertEqual(self.gate.take("mot de test ?", now=3), "mot de test ?")

    def test_question_budget_resets_at_turn_boundary(self):
        text = "é" * (MAX_QUESTION_BYTES // 2)
        self.gate.microphone(SPEECH)
        self.gate.final_segment(text, now=1)
        self.gate.end_turn()
        self.gate.microphone(SPEECH)
        self.gate.final_segment(text, now=2)
        self.assertEqual(self.gate.take(text, now=3), text)

    def test_invalid_or_blank_caption_consumes_attempt(self):
        for text in (None, "", " \n\t\u202f", "\ud800", "x" * (MAX_QUESTION_BYTES + 1)):
            with self.subTest(text=text):
                gate = SpokenRequest()
                gate.microphone(SPEECH)
                with self.assertRaisesRegex(Rejected, "invalid_segment"):
                    gate.final_segment(text, now=1)
                with self.assertRaisesRegex(Rejected, "already_attempted"):
                    gate.take(text, now=2)

    def test_utf8_budget_includes_separator_and_never_truncates(self):
        self.gate.microphone(SPEECH)
        prefix = "é" * (MAX_QUESTION_BYTES // 2 - 1)
        self.gate.final_segment(prefix, now=1)
        with self.assertRaisesRegex(Rejected, "invalid_segment"):
            self.gate.final_segment("ok", now=2)
        with self.assertRaisesRegex(Rejected, "already_attempted"):
            self.gate.take(prefix, now=3)

    def test_a_short_sound_cannot_authorize_the_question(self):
        self.gate.microphone(SPEECH[:-2])
        self.gate.final_segment(QUESTION, now=1)
        with self.assertRaisesRegex(Rejected, "insufficient_speech"):
            self.gate.take(QUESTION, now=2)

    def test_bad_event_cannot_erase_or_extend_a_turn(self):
        for content in (
            {"turnComplete": 1},
            {"interrupted": False},
            {"inputTranscription": {"text": QUESTION, "finished": False}},
            {"turnComplete": True, "interrupted": True},
        ):
            with self.subTest(content=content):
                gate = SpokenRequest()
                gate.microphone(SPEECH)
                gate.final_segment(QUESTION, now=1)
                with self.assertRaisesRegex(Rejected, "invalid_event"):
                    gate.observe(content, now=2)
                with self.assertRaisesRegex(Rejected, "already_attempted"):
                    gate.take(QUESTION, now=3)

    def test_fresh_continuation_of_a_long_request_is_accepted(self):
        self.gate.microphone(SPEECH)
        self.gate.final_segment("Salut !", now=1)
        self.gate.final_segment(QUESTION, now=10)
        self.assertEqual(self.gate.take(QUESTION, now=12), "Salut ! " + QUESTION)

    def test_stale_final_segment_consumes_attempt(self):
        self.gate.microphone(SPEECH)
        self.gate.final_segment("Quel est le", now=1)
        self.gate.final_segment("mot de test ?", now=10)
        with self.assertRaisesRegex(Rejected, "expired"):
            self.gate.take("mot de test ?", now=20)
        self.gate.end_turn()
        self.gate.microphone(SPEECH)
        self.gate.final_segment(QUESTION, now=12)
        with self.assertRaisesRegex(Rejected, "already_attempted"):
            self.gate.take(QUESTION, now=13)

    def test_only_the_actual_last_segment_can_trigger_the_handoff(self):
        self.gate.microphone(SPEECH)
        self.gate.final_segment(QUESTION, now=1)
        with self.assertRaisesRegex(Rejected, "segment_mismatch"):
            self.gate.take("Model paraphrase", now=2)

    def test_spoken_wording_is_preserved_verbatim(self):
        for text in (
            QUESTION,
            "Quelle est le mot du test\u202f?",
            "  Quel est le maux de teste ?\n",
            "¿Qué significa «déjà vu»?",
            "テストの結果は？",
            "Hi, could you check the last 3 tests and tell me which one took the longest to run?",
        ):
            with self.subTest(text=text):
                gate = SpokenRequest()
                gate.microphone(SPEECH)
                gate.final_segment(text, now=1)
                self.assertEqual(gate.take(text, now=2), text)
                gate.end_turn()
                with self.assertRaisesRegex(Rejected, "already_attempted"):
                    gate.take(text, now=3)


class TurnEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_the_new_question_reaches_the_handoff(self):
        for boundary in ("turnComplete", "interrupted"):
            with self.subTest(boundary=boundary):
                await self.replay(boundary)

    async def replay(self, boundary):
        gate = SpokenRequest()
        worker = Call({}, share_session=False)
        worker.tools = {"delegate": {}}

        def transcript(segment, text, *, role="user", final=True):
            worker.transcript(SimpleNamespace(id=segment, role=role, content=text, final=final))

        def observe_all(now):
            fields = []
            while not worker.outgoing.empty():
                _, message = worker.outgoing.get_nowait()
                content = message["serverContent"]
                gate.observe(content, now=now)
                fields.extend(content)
            return fields

        gate.microphone(SPEECH)
        transcript("greeting", "Bonjour")
        worker.state_changed(SimpleNamespace(state="speaking"))
        worker.audio(SPEECH[:1920])
        transcript("reply", "Bonjour !", role="assistant")
        self.assertEqual(observe_all(1), ["inputTranscription", "modelTurn", "outputTranscription"])
        if boundary == "interrupted":
            transcript("first", "Quel", final=False)
        else:
            worker.state_changed(SimpleNamespace(state="listening"))
        self.assertEqual(observe_all(2), [boundary])

        # Fresh speech arrives after the boundary. The original turn has expired.
        gate.microphone(SPEECH)
        transcript("first", "Quel est le")
        transcript("last", "mot de test ?")
        self.assertEqual(observe_all(20), ["inputTranscription", "inputTranscription"])
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            response = tasks.create_task(worker.invoke("delegate", {"text": "Model framing"}))
            _, message = await worker.outgoing.get()
            (item,) = message["toolCall"]["functionCalls"]
            self.assertEqual(item["args"], {"text": "mot de test ?"})
            self.assertEqual(gate.take(item["args"]["text"], now=21), QUESTION)
            worker.complete({"id": item["id"], "name": item["name"], "response": {"result": "ok"}})
        self.assertEqual(response.result(), "ok")
