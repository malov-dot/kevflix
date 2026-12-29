"""Word-aligned possessive endings in otherwise clear Russian speech."""
import copy
import unittest

from relay.dialogue_units import group_spoken_dialogue, group_units


def case(verb="будут", word="наши"):
    noun = {"был":"Билет", "была":"Сумка"}.get(verb, "Билеты")
    words = [dict(start=a,end=b,text=text,probability=.9)
             for a,b,text in [(1,2,noun), (2,2.5,verb), (3,3.4,word)]]
    left = dict(id="a", text=noun+" "+verb, speaker="DIART_D002", start=1, end=2.5,
                language="ru", basis="audio", words=words[:2], probability=.9)
    right = dict(id="b", text=word, speaker=None, start=3, end=3.4,
                 language="ru", basis="audio", words=words[2:], probability=.9,
                 nonverbal="nonspeech_burst:sneeze", unclear=True)
    turns = [dict(start=1,end=2.5,speaker="DIART_D002"),dict(start=3,end=3.4,speaker="DIART_D002")]
    evidence = dict(a=dict(events={"Speech":.82}), b=dict(events={"Sneeze":.26,"Speech":.06}))
    return dict(cues=[left,right], captions=[], turns=turns, evidence=evidence, segments=[dict(words=copy.deepcopy(words))],
                origin=0, end=10, render_start=0, render_end=9, fragment_seconds=1.5)


class SpokenEndingTests(unittest.TestCase):
    def unchanged(self, data):
        actual = group_spoken_dialogue(**data)
        expected = group_units(**{k:v for k,v in data.items() if k not in ("segments","evidence")})
        self.assertEqual(actual, expected)
        self.assertTrue(actual[0][-1]["unclear"])

    def test_verified_ending_joins_only_its_own_sentence(self):
        for verb,word in (("будут","наши"), ("были","твои"), ("был","ваш"), ("была","моя")):
            data = case(verb, word)
            original = copy.deepcopy(data)
            units, issues = group_spoken_dialogue(**data)
            self.assertFalse(issues)
            self.assertEqual(len(units),1)
            self.assertEqual(units[0]["text"], data["cues"][0]["text"]+" "+word)
            self.assertEqual(units[0]["source_cue_ids"], ["a","b"])
            self.assertEqual(units[0]["recovered_ending"]["cue"], "b")
            self.assertEqual(data, original)

    def test_music_and_nonspeech_keep_their_audio(self):
        for event, score in (("Music",.3),("Singing",.04),("Chant",.03),("Sneeze",.6),("Speech",0)):
            data = case()
            data["evidence"]["b"]["events"][event] = score
            self.unchanged(data)
        for change in (dict(nonverbal="singing_continuation"),dict(nonverbal="nonspeech_burst:cough"),
                       dict(overlapped=True),dict(singing=True),dict(language="en"),dict(speaker="different")):
            data = case()
            data["cues"][1].update(change)
            self.unchanged(data)

    def test_separate_actor_weak_words_or_fragment_stay_original(self):
        for verb, word in (("будут.","наши"), ("будут","наш"), ("стали","ваши"), ("будут","Апчхи")):
            self.unchanged(case(verb,word))
        data = case()
        data["turns"][-1]["speaker"]="other"
        self.unchanged(data)
        data = case()
        data["turns"][-1]["end"]=3.1
        self.unchanged(data)
        data = case()
        data["segments"][0]["words"][-1]["probability"]=.5
        self.unchanged(data)
        data = case()
        data["segments"]=[]
        self.unchanged(data)
        data = case()
        data["render_end"]=3
        self.unchanged(data)
        data = case()
        data["evidence"]=None
        self.unchanged(data)

    def test_real_time_origin_and_missing_event(self):
        data = case()
        for cue in data["cues"]:
            for item in [cue, *cue["words"]]:
                item["start"] += 900
                item["end"] += 900
        for t in data["turns"]:
            t["start"] += 900
            t["end"] += 900
        data.update(origin=900, end=910, render_start=900, render_end=909)
        self.assertEqual(len(group_spoken_dialogue(**data)[0]),1)
        data["evidence"].pop("b")
        self.unchanged(data)

    def test_ambiguous_words_require_context(self):
        from relay import russian
        row = dict(language="ru", text="Если я пришу...", before="Клянусь!", after="Ты мне веришь?")
        self.assertEqual(russian.request(row)["text"], "Если я вру...")
        self.assertEqual(russian.alone(row), dict(text="Если я вру...", language="ru"))
        for change in (dict(before="Я скоро буду."),dict(after="Когда именно?"),
                       dict(text="Если я приду."),dict(language="uk")):
            other = dict(row, **change)
            self.assertEqual(russian.request(other), other)

    def test_isolated_imperative_keeps_source_words(self):
        from relay import russian
        cues = [dict(id=i, start=t, end=t+.4, text=s, language="ru", probability=.95)
                for i,(t,s) in enumerate([(1,"Дай!"),(3,"На"),(5,"Спасибо.")])]
        def prepared(cues):
            rows = copy.deepcopy(cues)
            russian.add_neighbours(rows, cues)
            return rows[1]["text"]
        self.assertEqual(prepared(cues), "Держи!")
        self.assertEqual(cues[1]["text"], "На")
        self.assertEqual(prepared(cues[:2]),"На")
        for language in ("uk", "bg"):
            foreign = copy.deepcopy(cues)
            foreign[1]["language"] = language
            self.assertEqual(prepared(foreign), "На")
        cues[2]["text"]="столе."
        self.assertEqual(prepared(cues),"На")  # A 1.6 s hesitation inside a phrase.
        cues[2].update(start=3.45,text="столе.")
        self.assertEqual(prepared(cues),"На")
