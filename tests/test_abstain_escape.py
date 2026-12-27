"""An "irrelevant" option takes the unrelated reason out of abstain.p, and nothing else changes."""
import numpy as np

from horopter.abstain import AbstainHead, has_escape

HEAD = AbstainHead(np.zeros(21), np.ones(21), np.zeros(21), -2.0)      # P(wrong) = 0.1192 for any answer
D = {"f": np.zeros(21, np.float32), "unrel": 0.97}


def choice(*names):
    return {"type": "choice", "instructions": "?", "criteria": {n: n for n in names}}


def test_which_questions():
    for n in ("irrelevant", "not_applicable", "Not applicable", "N/A", "does_not_apply", "unrelated"):
        assert has_escape(choice("yes", "no", n)), n
    assert not has_escape(choice("yes", "no", "more_info"))
    assert not has_escape({"type": "noul", "instructions": "Is this irrelevant?"})
    assert not has_escape({"type": "score", "instructions": "?", "criteria": ["irrelevant", "relevant"]})


def test_p():
    a, b = HEAD.served(D), HEAD.served(D, escape=True)
    assert a["p"] == 0.97 and b["p"] == b["model_uncertainty"] == 0.1192
    assert a["reasons"] == b["reasons"]
