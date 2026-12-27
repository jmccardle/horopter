"""Answering "irrelevant" takes the unrelated reason out of abstain.p; answering anything else does not."""
import numpy as np

from horopter.abstain import AbstainHead, says_unrelated

HEAD = AbstainHead(np.zeros(21), np.ones(21), np.zeros(21), -2.0)      # P(wrong) = 0.1192 for any answer
D = {"f": np.zeros(21, np.float32), "unrel": 0.97}


def choice(*names):
    return {"type": "choice", "instructions": "?", "criteria": {n: n for n in names}}


def test_which_answers():
    for n in ("irrelevant", "not_applicable", "Not applicable", "N/A", "does_not_apply", "unrelated"):
        assert says_unrelated(choice("yes", "no", n), [.1, .2, .7]), n
        assert not says_unrelated(choice("yes", "no", n), [.1, .6, .3]), n        # offered, but not the answer
    assert not says_unrelated(choice("yes", "no", "more_info"), [.1, .2, .7])
    assert not says_unrelated({"type": "noul", "instructions": "Is this irrelevant?"}, [.9, .1])
    assert not says_unrelated({"type": "score", "instructions": "?", "criteria": ["irrelevant", "relevant"]}, [.9, .1])


def test_p():
    a, b = HEAD.served(D), HEAD.served(D, escape=True)
    assert a["p"] == 0.97 and b["p"] == b["model_uncertainty"] == 0.1192
    assert a["reasons"] == b["reasons"]
