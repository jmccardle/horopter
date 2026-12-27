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
    """Words of the state that the model's evidence head marks for one option. Only filled in when asked for:
    decide(..., evidence="chosen") (the winning option) or "all".

    text, start, end   the words, and their character offsets in the state
    role               "support" or "refute": the channel that fired. One option can have both.
    option             the option it is about: a label, or True / False for a Noul
    weight             the highest token score in the span, 0 to 1. Spans start at 0.5 unless a threshold is given.
    """

    def __init__(self, span, option):
        self.text, self.start, self.end = span["text"], span["start"], span["end"]
        self.role, self.weight, self.option = span["role"], span["weight"], option

    def __repr__(self):
        option = _quote(self.option) if isinstance(self.option, str) else self.option
        return f"<Evidence {_quote(self.text)} [{self.start}:{self.end}], {self.role}s {option}>"


class Relation:
    """How the state bears on one option, read as a claim ("the answer is yes", "the answer is History class").

    support        the state says the claim is true
    refute         the state says it is false
    undetermined   the state does not settle it

    Source: the model's relation head, once per option; the three are probabilities and add up to 1. Options are judged
    independently, so support does not add up to 1 across options: all of them can be refuted, or several supported.
    The answer's probabilities come from comparing the options' support (see Answer).
    """

    def __init__(self, r):
        self.support, self.refute, self.undetermined = r["support"], r["refute"], r["undetermined"]

    def __repr__(self):
        return f"<Relation {self._text()}>"

    def _text(self):
        return f"support: {self.support:.2f}, refute: {self.refute:.2f}, undetermined: {self.undetermined:.2f}"


class Answer:
    """What NoulAnswer, ChoiceAnswer and ScoreAnswer have in common.

    question    the question's text
    relation    {option: Relation}: how the state bears on each option. Options are labels, or True / False for a Noul.
    relevance   the probability that the state bears on the question at all. Low means the question is about something
                the state does not discuss, whatever the answer says. Source: the relation head, on the question alone.
    p_wrong     the estimated probability that this answer is wrong; use it as a threshold for asking someone else.
                Source: the larger of 1 - relevance and a calibrated logistic regression over the probabilities,
                relation, relevance and evidence scores. If a Choice is answered with an option named like
                "irrelevant" or "not_applicable" it is the regression alone, since that is the right answer for an
                unrelated state. It is an estimate from held-out questions: check the threshold on your own data.
    evidence    [Evidence], empty unless decide() was called with evidence="chosen" or "all"
    raw         this answer as JSON

    The answer's probabilities are the options' support values scaled to add up to 1 (after raising each to a fitted
    power near 1). They compare the options with each other, so a clear winner can still have low support: then it is
    the best of options that the state does not back. relation shows that; the probabilities do not.

    relation and evidence are empty, and relevance and p_wrong None, if the server or model name does not send them
    ("-strict" names).
    """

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
    """The answer to a yes/no question; see Answer for relation, relevance, p_wrong and evidence.

    noul           the probability of yes, 0 to 1, printed as "yes". Decide on this one. It compares the support for
                   "yes" (relation[True]) with the support for "no" (relation[False]): lower than support when both have
                   some, higher when neither has much.
    support, refute, undetermined
                   how the state bears on "yes": the values of relation[True]. None on "-strict" model names.
                   undetermined stays low for yes/no questions with the released models, also when the state does not
                   give the answer: the model then says refute. Do not use it to detect a missing answer. relevance and
                   p_wrong catch questions the state has nothing to do with, but not every missing detail.
    """

    def __init__(self, question, raw):
        super().__init__(question, raw, {"true": True, "false": False})
        self.noul = raw["noul"]
        r = self.relation.get(True)
        self.support, self.refute, self.undetermined = (r.support, r.refute, r.undetermined) if r else (None,) * 3

    def _text(self):
        return f"yes: {self.noul:.2f}" + (f", {self.relation[True]._text()}" if self.relation else "")


class ChoiceAnswer(Answer):
    """The answer to a Choice; see Answer for relation, relevance, p_wrong and evidence.

    choice          the most probable label
    probabilities   {label: probability}, adding up to 1
    confidence      the winner's probability rescaled so that 0 is chance (1/n for n options) and 1 is certain. Not
                    the probability of being right: that is 1 - p_wrong.
    """

    def __init__(self, question, raw):
        super().__init__(question, raw, {k: k for k in raw["probabilities"]})
        self.choice, self.confidence, self.probabilities = raw["choice"], raw["confidence"], dict(raw["probabilities"])

    def _text(self):
        return f"{_quote(self.choice)}, confidence: {self.confidence:.2f}"


class ScoreAnswer(Answer):
    """The answer to a Score; see Answer for relation, relevance, p_wrong and evidence.

    probabilities   {label: probability} in the order of the levels, adding up to 1
    level           the most probable label
    score           the expected level as a number: 0 is the first level, 1 the second, and values in between mean the
                    probability is spread over several levels
    confidence      the probability of the level nearest to score
    """

    def __init__(self, question, raw, labels):
        names = {str(i): name for i, name in enumerate(labels)}
        super().__init__(question, raw, names)
        self.score, self.confidence = raw["score"], raw["confidence"]
        self.probabilities = {name: raw["probabilities"][i] for i, name in names.items()}
        self.level = max(self.probabilities, key=self.probabilities.get)

    def _text(self):
        return ", ".join(f"{_quote(k)}: {p:.2f}" for k, p in self.probabilities.items())


class FieldAnswer:
    """One extracted field.

    name         the field's name
    value        the extracted value, or None if the state does not seem to give one
    p_null       the probability that the state does not give it; value is None above null_threshold (default 0.5)
    confidence   (1 - p_null) times the evidence score of the value; p_null when value is None. Not calibrated.
    raw          this answer as JSON, with the span(s) the value was read from
    """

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
