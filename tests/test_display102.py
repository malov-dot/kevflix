import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from relay.actor_pipeline import caption_reserve, original_dialogue_rows, translate_original_dialogue
from relay.movie_faults import MovieContentFallback, MovieConfigurationError, MovieCancelled, MovieResourceWait
from relay.tv import TVService, youtube_dialogue_captions


def cue(ident, start, **values):
    return dict(id=ident, start=start, end=start+.26, language="ru", text="Пожалуйста.", probability=.91, **values)


class DisplayTests(unittest.TestCase):
    def test_short_transliteration_is_not_an_english_line(self):
        from relay.nonverbal import translation_artifact_reason as reason
        for source, english in (("На","Na."), ("Нет!", "Net!"), ("Да.","Da."), ("Спасибо","Spasibo.")):
            self.assertEqual(reason(english, source), "transliteration_not_translation")
        for source, english in (("На!","Here!"), ("Анна","Anna."), ("Виктор", "Viktor.")):
            self.assertIsNone(reason(english, source))

    def test_missing_voice_only(self):
        rows = [cue("a", 1), cue("b", 2, singing=True), cue("c", 3, nonverbal="singing_continuation"),
                cue("d", 4, unclear=True), cue("e", 5), cue("f", 6), cue("g", 7)]
        rows[4]["probability"] = .2
        rows[5]["language"] = "en"
        reasons = {r["id"]: ["actor_reference_unavailable"] for r in rows}
        reasons["g"].append("uncertain_transcript")
        self.assertEqual([r["id"] for r in original_dialogue_rows(rows, reasons)], ["a"])
        self.assertNotIn("english", rows[0])

    def test_spoken_and_display_answers_separate(self):
        rows = [cue("a", 1)]
        extra = [cue("b", 2), cue("c", 3), cue("d", 4), cue("e", 5)]
        extra[3]["text"] = "100."
        spoken = [("You're welcome.", "test")]
        answers = spoken + [("Please.", "test"), ("Пожалуйста.", "test"),
                            MovieContentFallback("translation_empty", "test"), ("100.", "test")]
        report = {}
        translate = Mock(return_value=answers[1:4])
        translate_original_dialogue(rows, extra, rows+extra, translate, report)
        self.assertEqual(report["original_dialogue_english"], {"b":"Please."})
        self.assertEqual(len(translate.call_args[0][0]), 3)
        unused = Mock()
        translate_original_dialogue(rows, extra[3:], rows+extra, unused, report)
        unused.assert_not_called()
        self.assertEqual(report["original_dialogue_english"], {"e":"100."})
        self.assertEqual(rows, [cue("a", 1)])
        translate.reset_mock()
        translate_original_dialogue([], extra, extra, translate, {})
        translate.assert_not_called()

    def test_display_failure_cannot_cancel_speech_or_swallow_resource_holds(self):
        a, b = cue("a", 1), cue("b", 3)
        def run(translate):
            report = {}
            translate_original_dialogue([a], [b], [a,b], translate, report)
            return report
        for failure in (MovieConfigurationError("test","test"), ValueError("empty"), RuntimeError("unsupported")):
            self.assertIn("optional_caption_error", run(Mock(side_effect=failure)))
            self.assertFalse(run(Mock(return_value=[failure])))
        self.assertIn("optional_caption_error", run(Mock(return_value=[])))
        for error in (MovieCancelled("test","test"), MovieResourceWait("test","test"), MemoryError()):
            for call in (Mock(side_effect=error), Mock(return_value=[error])):
                with self.assertRaises(type(error)):
                    run(call)

        for cause in (MemoryError(), MovieResourceWait("x","x"), MovieCancelled("x","x")):
            error = MovieConfigurationError("backend", "test")
            error.__cause__ = cause
            for call in (Mock(side_effect=error), Mock(return_value=[error])):
                with self.assertRaises(type(cause)):
                    run(call)

    def test_fresh_caption_request_and_safe_playback_reserve(self):
        tv = dict(job_id="x", job_revision=3, dub=True, observed=99, position=7,
                  ready_through=38, state="playing", caption_request="dub_gaps")
        def reserve(*sessions):
            store = Mock()
            store.records.return_value = [dict(payload=v) for v in sessions]
            return caption_reserve(store, "x", 3, 100)
        self.assertTrue(reserve(tv))
        self.assertFalse(reserve())
        for change in (dict(caption_request="off"), dict(observed=90), dict(state="buffering"),
                       dict(job_revision=4), dict(ready_through=37), dict(state="paused")):
            self.assertFalse(reserve(dict(tv, **change)))
        self.assertFalse(reserve(tv, dict(tv, ready_through=22)))

    def test_cross_chunk_publication_wins_and_speech_caps_extensions(self):
        p = dict(cues=[cue("a",10,english="Go!"),cue("b",12,english="Come!")],beta_runtime_fallback={"a":[], "b":[]})
        q = dict(cues=[cue("c",12.7,english="Okay.")],published_cue_ids=["a","c"])
        result = youtube_dialogue_captions([dict(state="ready",payload=v) for v in (p,q)],1,gaps_only=True)
        self.assertEqual(result, [dict(start=12,end=12.7,text="Come!")])

    def test_selectable_on_demand(self):
        value = dict(streams=[], job_id="test", yt_range=True, dub=True, subtitles="off")
        tv = SimpleNamespace(session=lambda *_: value, status=lambda *_: value, wake=Mock())
        def pick(track):
            return TVService.control(tv, "x", "y", "subtitles", subtitles=track)["subtitles"]
        self.assertEqual(pick("dub_gaps"), "dub_gaps")
        self.assertEqual(pick("off"), "off")
        value["job_id"] = None
        with self.assertRaises(ValueError):
            pick("dub_gaps")
        value.update(yt_range=False, job_id="other")
        with self.assertRaises(ValueError):
            pick("dub_gaps")

    def test_fallback_track_is_english_only_deduplicated_and_seek_relative(self):
        cues = [cue("a", 30, english="Published."), cue("b", 31),
                cue("c", 32, english="Wait & listen."), cue("d", 34, singing=True, english="Song."),
                cue("e", 35)]
        payload = dict(cues=cues, revision=2, published_cue_ids=["a"],
                       beta_original_fallback={"b":["actor_reference_unavailable"]},
                       original_dialogue_english={"b":"Please."},
                       beta_runtime_fallback={i:["speech_timing_overrun"] for i in "acd"})
        chunk = dict(state="ready", payload=payload)
        chunks = [dict(chunk, state="preparing"), dict(chunk, payload=dict(payload, revision=1))]
        self.assertFalse(youtube_dialogue_captions(chunks, 2, gaps_only=True))
        chunks.extend([chunk, dict(chunk, state="approved")])
        tv = Mock()
        tv.store.chunks.return_value = chunks
        value = dict(start_index=6, segment_seconds=5, job_id="x", job_revision=2,
                     dub=True, subtitles="dub_gaps", yt_range=True)
        text = TVService.captions(tv, value).decode()
        self.assertEqual(text.count("-->"), 2)
        self.assertIn("00:00:01.000 --> 00:00:02.000\nPlease.", text)
        self.assertIn("00:00:02.000 --> 00:00:03.400\nWait &amp; listen.", text)
        self.assertNotIn("Published.", text)
        full = TVService.captions(tv, dict(value, subtitles="dub")).decode()
        self.assertIn("Published.", full)
        self.assertNotIn("Song.", full)
        self.assertNotIn("Пожалуйста.", full)
