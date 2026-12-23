# SPDX-License-Identifier: MIT
"""Question objects -> wire format, wire answers -> answer objects. No torch, no model."""
import pytest

import horopter
from horopter import Choice, Noul, Score
from horopter.answers import Decisions, wire_questions

REL = {"support": 0.91, "refute": 0.06, "undetermined": 0.03}
QS = [Noul("is it correct?"), Choice("which class?", ["History class", "Math class"]),
      Score("what level?", ["elementary", "primary", "secondary"])]
RAW = {"model": "horopter", "answers": {
    "q0": {"type": "noul", "noul": 0.73, "horopter": {
        "relation": {"true": REL, "false": REL, "relevance": 0.99}, "abstain": {"p": 0.28},
        "evidence": [{"start": 25, "end": 30, "text": "Paris", "weight": 0.5, "role": "support", "option": "true"}]}},
    "q1": {"type": "choice", "choice": "History class", "confidence": 0.94,
           "probabilities": {"History class": 0.97, "Math class": 0.03}},
    "q2": {"type": "score", "score": 0.26, "confidence": 0.75, "probabilities": {"0": 0.75, "1": 0.24, "2": 0.01},
           "horopter": {"relation": {"0": REL, "1": REL, "2": REL, "relevance": 1.0}, "abstain": {"p": 0.1},
                        "evidence": [{"start": 0, "end": 3, "text": "The", "weight": 0.6, "role": "refute",
                                      "option": "1"}]}},
    "city": {"type": "text", "value": "Paris", "p_null": 0.04, "span": [25, 30], "confidence": 0.66}}}


def test_wire_format():
    body, objs = wire_questions(QS)
    assert body == {
        "q0": {"type": "noul", "instructions": "is it correct?"},
        "q1": {"type": "choice", "instructions": "which class?", "criteria": {"History class": "", "Math class": ""}},
        "q2": {"type": "score", "instructions": "what level?", "criteria": ["elementary", "primary", "secondary"]}}
    assert list(objs.values()) == QS
    assert Choice("c", {"a": "first", "b": "second"}).to_json()["criteria"] == {"a": "first", "b": "second"}
    assert Score("s", {"low": "below 10", "high": ""}).to_json()["criteria"] == ["low: below 10", "high"]
    assert Noul("n", {True: "yes means", False: "no means"}).to_json()["criteria"] == {"true": "yes means",
                                                                                       "false": "no means"}
    assert list(wire_questions({"mine": QS[0]})[0]) == ["mine"]
    assert list(wire_questions(QS, {"q1": {}})[0]) == ["q0", "q2", "q3"]        # a field already uses q1
    js = {"q": {"type": "noul"}}
    assert wire_questions(js) == (js, None) and wire_questions(None) == (None, None)


def test_bad_questions():
    for bad, err in ((lambda: Choice("c", "abc"), TypeError), (lambda: Choice("c", ["a"]), ValueError),
                     (lambda: Score("s", ["a", "a"]), ValueError), (lambda: Noul("n", {"maybe": "x"}), ValueError),
                     (lambda: wire_questions(["is it?"]), TypeError),
                     (lambda: wire_questions({"a": QS[0], "b": {"type": "noul"}}), TypeError)):
        with pytest.raises(err):
            bad()


def test_answers():
    d = Decisions(RAW, wire_questions(QS)[1], {"city": {}})
    assert repr(d) == """[
<NoulAnswer "is it correct?", yes: 0.73, support: 0.91, refute: 0.06, undetermined: 0.03>
<ChoiceAnswer "which class?", "History class", confidence: 0.94>
<ScoreAnswer "what level?", "elementary": 0.75, "primary": 0.24, "secondary": 0.01>
<FieldAnswer "city", "Paris", confidence: 0.66>
]"""
    noul, choice, score, city = d
    assert len(d) == 4 and d[0] is noul is d["q0"] and d["city"] is city and d[-1] is city and d.raw is RAW
    assert (noul.noul, noul.support, noul.relevance, noul.p_wrong) == (0.73, 0.91, 0.99, 0.28)
    assert list(noul.relation) == [True, False] and noul.relation[True].support == noul.support
    assert repr(noul.evidence) == '[<Evidence "Paris" [25:30], supports True>]'
    assert choice.choice == "History class" and choice.probabilities["Math class"] == 0.03
    assert choice.relation == {} and choice.p_wrong is None                     # an answer without our extension
    assert score.level == "elementary" and score.score == 0.26 and score.relation["primary"].support == 0.91
    assert score.evidence[0].option == "primary" and city.value == "Paris"


def test_repr_edges():
    strict = Decisions({"answers": {"q0": {"type": "noul", "noul": 0.4}}}, {"q0": Noul('say "hi"\n' + "x" * 200)})
    assert repr(strict[0]).startswith(r'<NoulAnswer "say \"hi\"\n') and repr(strict[0]).endswith('…", yes: 0.40>')
    assert repr(QS[1]) == "Choice('which class?', ['History class', 'Math class'])" and repr(QS[0]) == "Noul('is it correct?')"
    assert repr(horopter.connect("http://x:1")) == '<horopter.client.Client "http://x:1">'


def test_client_sends_objects_and_returns_decisions(monkeypatch):
    h, sent = horopter.connect("http://x:1"), {}
    monkeypatch.setattr(h, "_call", lambda method, path, body=None: sent.update(body) or RAW)
    d = h.decide("s", QS, fields={"city": {"type": "text"}})
    assert isinstance(d, Decisions) and len(d) == 4 and sent["questions"] == wire_questions(QS)[0]
    assert h.decide("s", {"q0": {"type": "noul"}}) is RAW                       # JSON in, JSON out
