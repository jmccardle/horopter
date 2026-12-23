# SPDX-License-Identifier: MIT
"""Question and answer objects for decide(): short to write, readable when printed. Standard library only.

    from horopter import Noul, Choice, Score
    decisions = h.decide("The capital of France is Paris", questions=[
        Noul("is the given answer correct?"),
        Choice("what subject teaches this?", ["History class", "Science class", "Math class"]),
        Score("What grade level is this?", ["elementary", "primary", "secondary"])])
    decisions[0].noul, decisions[1].choice, decisions[2].probabilities

Question objects in, answer objects out; JSON questions in ({"id": {"type": "noul", ...}}), the JSON body out.
decisions.raw is that body in either case.
"""
import json


def _quote(x, limit=80):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return json.dumps(s if len(s) <= limit else s[:limit - 1] + "…", ensure_ascii=False)


# ------------------------------------------------------------------------------------------------- questions
def _labelled(kind, criteria):
    """[label, ...] or {label: description} -> {label: description}; in a list the label is the whole criterion."""
    if isinstance(criteria, dict):
        out = {str(k): v for k, v in criteria.items()}
    elif isinstance(criteria, (list, tuple)):
        out = {str(c): "" for c in criteria}
    else:
        raise TypeError(f"{kind} criteria: a list of labels or a dict of label -> description, "
                        f"not {type(criteria).__name__}")
    if len(out) < len(criteria):
        raise ValueError(f"{kind} criteria: the labels must be different from each other")
    if len(out) < 2:
        raise ValueError(f"{kind} criteria: at least 2 are needed")
    return out


class Question:
    """instructions: the question. criteria: what the possible answers are, or mean."""
    type = None

    def __init__(self, instructions, criteria=None):
        self.instructions, self.criteria = instructions, criteria

    def to_json(self):
        """This question in the wire format."""
        return {"type": self.type, "instructions": self.instructions,
                **({"criteria": self.criteria} if self.criteria else {})}

    def __repr__(self):
        c = self.criteria
        if self.type != "noul" and not any(c.values()):
            c = list(c)                                     # as it was written: labels only
        return f"{type(self).__name__}({self.instructions!r}{f', {c!r}' if c else ''})"


class Noul(Question):
    """A yes/no question. criteria (optional): {"true": what yes means, "false": what no means}."""
    type = "noul"

    def __init__(self, instructions, criteria=None):
        if criteria is not None:
            if not isinstance(criteria, dict):
                raise TypeError('Noul criteria: a dict {"true": ..., "false": ...}')
            criteria = {{True: "true", False: "false"}.get(k, k): v for k, v in criteria.items()}
            if set(criteria) - {"true", "false"}:
                raise ValueError(f'Noul criteria: the keys are "true" and "false", not {sorted(map(str, criteria))}')
        super().__init__(instructions, criteria)


class Choice(Question):
    """Pick one. criteria: a list of labels, or {label: description}."""
    type = "choice"

    def __init__(self, instructions, criteria):
        super().__init__(instructions, _labelled("Choice", criteria))


class Score(Question):
    """A place on a scale. criteria: the levels, lowest first: a list of labels, or {label: description}."""
    type = "score"

    def __init__(self, instructions, criteria):
        super().__init__(instructions, _labelled("Score", criteria))

    def to_json(self):          # the wire format has level texts and no labels: "label: description", as for a choice
        def text(k, d):
            return k if not d or d == k else f"{k}: {d if isinstance(d, str) else json.dumps(d, sort_keys=True)}"
        return {"type": "score", "instructions": self.instructions,
                "criteria": [text(k, d) for k, d in self.criteria.items()]}


def wire_questions(questions, fields=None):
    """questions as given to decide() -> (JSON questions, {id: Question}), or (questions, None) if they are JSON."""
    if isinstance(questions, Question):
        questions = [questions]
    if isinstance(questions, (list, tuple)):
        ids = (f"q{i}" for i in range(len(questions) + len(fields or ())))
        ids = (i for i in ids if i not in (fields or ()))          # fields and questions share the answers object
        objs = dict(zip(ids, questions))
    elif isinstance(questions, dict) and any(isinstance(q, Question) for q in questions.values()):
        objs = dict(questions)
    else:
        return questions, None
    for q in objs.values():
        if not isinstance(q, Question):
            raise TypeError(f"questions: Noul, Choice and Score objects only, or JSON only ({{id: {{'type': ...}}}}); "
                            f"got {q!r}")
    return {k: q.to_json() for k, q in objs.items()}, objs


# ------------------------------------------------------------------------------------------------- answers
class Evidence:
    """Words of the state that support or refute one option: text, start, end, role, option, weight."""

    def __init__(self, span, option):
        self.text, self.start, self.end = span["text"], span["start"], span["end"]
        self.role, self.weight, self.option = span["role"], span["weight"], option

    def __repr__(self):
        return f"<Evidence {_quote(self.text)} [{self.start}:{self.end}], {self.role}s {_quote(self.option)}>"


class Relation:
    """How the state bears on one option: support, refute, undetermined (they add up to 1)."""

    def __init__(self, r):
        self.support, self.refute, self.undetermined = r["support"], r["refute"], r["undetermined"]

    def __repr__(self):
        return f"<Relation {self._text()}>"

    def _text(self):
        return f"support: {self.support:.2f}, refute: {self.refute:.2f}, undetermined: {self.undetermined:.2f}"


class Answer:
    """question: its text. relation: {option: Relation}. relevance: does the state bear on the question at all.
    p_wrong: the probability that this answer is wrong. evidence: [Evidence]. raw: the JSON answer.
    relation, relevance and p_wrong are empty or None from a server or model name without them (-strict)."""

    def __init__(self, question, raw, labels):
        ext = raw.get("horopter") or raw.get("mbnli") or {}
        rel = ext.get("relation") or {}
        self.question, self.raw = question, raw
        self.relation = {name: Relation(rel[key]) for key, name in labels.items() if key in rel}
        self.relevance = rel.get("relevance") if self.relation else None
        self.p_wrong = (ext.get("abstain") or {}).get("p")
        self.evidence = [Evidence(s, labels.get(s["option"], s["option"])) for s in ext.get("evidence") or ()]

    def __repr__(self):
        return f"<{type(self).__name__} {_quote(self.question)}, {self._text()}>"


class NoulAnswer(Answer):
    """noul: the probability of yes. support / refute / undetermined: how the state bears on "yes"."""

    def __init__(self, question, raw):
        super().__init__(question, raw, {"true": "true", "false": "false"})
        self.noul = raw["noul"]
        r = self.relation.get("true")
        self.support, self.refute, self.undetermined = (r.support, r.refute, r.undetermined) if r else (None,) * 3

    def _text(self):
        return f"yes: {self.noul:.2f}" + (f", {self.relation['true']._text()}" if self.relation else "")


class ChoiceAnswer(Answer):
    """choice: the chosen label. confidence: 0 (no better than chance) to 1. probabilities: {label: probability}."""

    def __init__(self, question, raw):
        super().__init__(question, raw, {k: k for k in raw["probabilities"]})
        self.choice, self.confidence, self.probabilities = raw["choice"], raw["confidence"], dict(raw["probabilities"])

    def _text(self):
        return f"{_quote(self.choice)}, confidence: {self.confidence:.2f}"


class ScoreAnswer(Answer):
    """score: the expected level, 0 = the first. level: the most probable label. probabilities: {label: probability}."""

    def __init__(self, question, raw, labels):
        names = {str(i): name for i, name in enumerate(labels)}
        super().__init__(question, raw, names)
        self.score, self.confidence = raw["score"], raw["confidence"]
        self.probabilities = {name: raw["probabilities"][i] for i, name in names.items()}
        self.level = max(self.probabilities, key=self.probabilities.get)

    def _text(self):
        return ", ".join(f"{_quote(k)}: {p:.2f}" for k, p in self.probabilities.items())


class FieldAnswer:
    """name, value (None if the state does not give it), p_null, confidence, raw: the JSON answer."""

    def __init__(self, name, raw):
        self.name, self.raw = name, raw
        self.value, self.p_null, self.confidence = raw.get("value"), raw.get("p_null"), raw.get("confidence")

    def __repr__(self):
        v = _quote(self.value) if isinstance(self.value, str) else repr(self.value)
        c = "" if self.confidence is None else f", confidence: {self.confidence:.2f}"
        return f"<FieldAnswer {_quote(self.name)}, {v}{c}>"


class Decisions:
    """The answers, in the order the questions were asked, then the fields. Iterate, index by position, or by id (the
    dict key of a question, the name of a field). raw: the JSON body (usage, timings, state id)."""

    def __init__(self, raw, questions, fields=None):
        self.raw, self._by_id = raw, {}
        for k, q in questions.items():
            a = raw["answers"][k]
            self._by_id[k] = (NoulAnswer(q.instructions, a) if q.type == "noul" else
                              ChoiceAnswer(q.instructions, a) if q.type == "choice" else
                              ScoreAnswer(q.instructions, a, q.criteria))
        for k in fields or ():
            self._by_id[k] = FieldAnswer(k, raw["answers"][k])
        self._list = list(self._by_id.values())

    def __iter__(self):
        return iter(self._list)

    def __len__(self):
        return len(self._list)

    def __getitem__(self, key):
        return self._by_id[key] if isinstance(key, str) else self._list[key]

    def __repr__(self):
        return "\n".join(["[", *map(repr, self._list), "]"])
