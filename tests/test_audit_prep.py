# SPDX-License-Identifier: MIT
"""Scorer metrics, adapter dev split, free stance split, mismatch topics and the prod4 label fixes (CPU, no model)."""
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parents[1]
for p in ("", "eval", "training", "training/data"):
    sys.path.insert(0, str(ROOT / p))

import audit_fixes as AF  # noqa: E402
import metrics as M  # noqa: E402
import train_adapter as TA  # noqa: E402
import train_joint as TJ  # noqa: E402
from horopter.losses import free_stance_ce, typed_stance_loss  # noqa: E402


def test_auroc_ties():
    assert M.auroc([1, 0, 1, 0], [0.5] * 4) == 0.5                    # argsort ranks gave an order-dependent value
    y, s = [1, 1, 0, 0, 1, 0], [.9, .5, .5, .1, .5, .7]
    brute = np.mean([(a > b) + 0.5 * (a == b) for a, u in zip(s, y) if u for b, v in zip(s, y) if not v])
    assert M.auroc(y, s) == pytest.approx(brute)
    assert np.isnan(M.auroc([1, 1], [0, 1]))
    assert M.wauroc(y, s, np.ones((1, 6), np.float32))[0] == pytest.approx(brute)
    w = np.array([[2, 1, 0, 3, 1, 1]], np.float32)
    rep = [i for i, n in enumerate(w[0].astype(int)) for _ in range(n)]
    assert M.wauroc(y, s, w)[0] == pytest.approx(M.auroc([y[i] for i in rep], [s[i] for i in rep]))


def test_aurc_does_not_depend_on_tie_order():
    a, w = np.array([.1, .5, .5, .9]), np.array([0, 1, 0, 1])
    assert M.aurc(a, w) == pytest.approx(M.aurc(a[[0, 2, 1, 3]], w[[0, 2, 1, 3]]))


def test_bootstrap_resamples_whole_groups_inside_strata():
    W = M.boot(["a", "a", "b", "c", "d"], ["x", "x", "x", "y", "y"], n_boot=200)
    assert (W[:, 0] == W[:, 1]).all()
    assert (W[:, 0] + W[:, 2] == 2).all() and (W[:, 3] + W[:, 4] == 2).all()
    right = np.r_[np.ones(80), np.zeros(20)]
    lo, hi = M.acc_ci(right, range(100))
    assert 70 < lo < 80 < hi < 90                                     # about 80 +- 8


def test_calibration_values():
    c = M.calibration([[.8, .2], [.6, .4]], [0, 1])
    assert c["nll"] == pytest.approx(-(np.log(.8) + np.log(.4)) / 2, abs=1e-4)
    assert c["brier"] == pytest.approx((.08 + .72) / 2, abs=1e-4)


def test_e40_missing_answers_count_as_wrong(tmp_path):
    data, raw, out = tmp_path / "d", tmp_path / "r", tmp_path / "o"
    data.mkdir(), raw.mkdir()
    q = {"q": {"type": "noul", "instructions": "x?"}}
    meta = {"depth": {"q": 0}, "tree_id": "t", "binary": False, "has_conditions": False, "url": "u"}
    for s in ("proofwriter_cwa_d5_dev", "proofwriter_owa_d5_dev", "sharc_dev", "conditionalqa_dev"):
        m = dict(meta, depth=0) if s == "sharc_dev" else meta
        (data / f"{s}.jsonl").write_text("".join(json.dumps({"id": f"{s}{i}", "questions": q, "gold": {"q": "true"}, "meta": m}) + "\n"
                                                 for i in range(4)))
        a = [{"id": f"{s}0", "answers": {"q": {"noul": .9, "abstain": .1, "relevance": .9}}}, {"id": f"{s}1", "error": "500"},
             {"id": f"{s}2", "answers": {"q": {"noul": .2, "abstain": .7, "relevance": .9}}}]
        (raw / f"{s}__m.jsonl").write_text("".join(json.dumps(x) + "\n" for x in a))
    subprocess.run([sys.executable, str(ROOT / "eval/e40_score.py"), "--data", str(data), "--raw", str(raw), "--out", str(out),
                    "--models", "m", "--short", "m", "--n_boot", "50"], check=True, capture_output=True)
    r = json.load(open(out / "scores.json"))
    assert r["summary"]["conditionalqa_dev"]["m"] == 25.0             # 1 right of 4: one wrong, one error, one absent
    assert r["missing"]["conditionalqa_dev/m"] == 2
    assert r["abstention"]["conditionalqa_dev/m"]["auroc"] == 1.0


def test_dev_split_keeps_groups_whole():
    rows = [{"id": f"pol{i:05d}{t}/{r}", "state": f"{i}{t}{r}"} for i in range(100) for t in "ab" for r in ("json", "prose")]
    rows += [{"id": f"x{i}", "state": f"s{i // 3}"} for i in range(90)]
    random.Random(0).shuffle(rows)
    tr, dv = TA.split_dev(rows, 40)
    assert not {TA.group_of(r) for r in tr} & {TA.group_of(r) for r in dv}
    assert 40 <= len(dv) <= 48 and len(tr) + len(dv) == len(rows)
    assert TA.split_dev(rows, 40, "tail") == (rows[:-40], rows[-40:])


def test_free_stance_leaves_the_refute_undetermined_split_alone():
    rel = torch.tensor([[1.0, .3, 2.0, 0.], [-1., .5, .1, 0.]], requires_grad=True)
    t = torch.tensor([1.0, 0.0])
    free_stance_ce(rel, t).sum().backward()
    g = rel.grad[1]                                                   # not supported: refute and undetermined keep their ratio
    assert g[1] / g[2] == pytest.approx((torch.exp(rel[1, 1]) / torch.exp(rel[1, 2])).item(), rel=1e-4)
    it = [{"type": "choice", "target": [1.0, 0.0]}]
    assert typed_stance_loss([(None, rel)], it, "free").item() == pytest.approx(free_stance_ce(rel, t).mean().item())


def test_topic_questions_are_not_asked_of_the_same_topic():
    rows = []
    for i in range(40):
        its = [{"qid": "q", "topic": f"t{i % 2}"}, {"qid": "own"}]
        rows.append(({"id": str(i), "source": "s", "state": f"t{i % 2} {i}", "topic": f"t{i % 2}"}, its))
    by, seen = {"s": [r for r, _ in rows]}, Counter()
    for state, its in TJ.mismatched_rows(rows, random.Random(0), 500, by):
        for it in its:
            assert it.get("topic") != state.split()[0]
            seen[it["qid"]] += 1
    assert seen["q"] and seen["own"] > seen["q"]


def test_sharc_rules_that_share_a_question_are_one_group():
    row = lambda g, q, kind: ({"state": f"rule {g}\nUser question: {q}", "kind": kind}, {"g": g})  # noqa: E731
    g = AF.sharc_groups([row("a", "Q1", "yes"), row("b", "Q1", "more_info"), row("c", "Q1", "irrelevant"), row("c", "Q2", "no")])
    assert g["a"] == g["b"] != g["c"]


def test_cf_layout_and_content_words():
    a = "Passage: It rained.\nQuestion: did it rain"
    assert AF.labels(a) != AF.labels("Passage: It did not rain.")
    t = "Text 1: The man is not old."
    assert AF.content_words(t, range(7)) == [3, 5, 6]                 # man, not, old
