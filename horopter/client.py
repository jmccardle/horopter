# SPDX-License-Identifier: MIT
"""HTTP client for a Horopter server (or any server speaking the same format). Standard library only; uses httpx
when it is installed (pip install "horopter[client]": connection pooling).

    import horopter
    from horopter import Noul
    h = horopter.connect("http://127.0.0.1:8420")         # or horopter.local("jmccardle/horopter-0.4B")
    r = h.decide("Refunds within 30 days. The lamp was bought 12 days ago.", [Noul("Is a refund allowed?")],
                 fields={"days": {"type": "duration", "unit": "days"}}, evidence="chosen")
    r[0].noul, r["days"].value

Question objects (horopter.answers) get answer objects back. JSON questions ({"refund": {"type": "noul", ...}}) get the
server's JSON body as a dict (docs/API.md). Errors raise horopter.HoropterError(status, detail).
"""
import json
import urllib.error
import urllib.request

from .answers import Decisions, wire_questions

ROUTES = {"horopter": "/v1/horopter", "systemone": "/v1/systemone", "clairic": "/v1/clairic"}


class HoropterError(Exception):
    """A 4xx / 5xx answer: status and the server's detail."""
    def __init__(self, status, detail):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


def build_request(state, questions=None, fields=None, model=None, evidence=None, **extra):
    """The request body decide() sends; extra keys (reference_date, options, horopter, ...) are passed through."""
    body = {"state": state}
    if questions:
        body["questions"] = questions
    if fields:
        body["fields"] = fields
    if model:
        body["model"] = model
    if evidence:
        ext = dict(extra.pop("horopter", None) or {})
        ext["evidence"] = evidence if isinstance(evidence, dict) else {"mode": evidence}
        body["horopter"] = ext
    body.update(extra)
    return body


class Client:
    def __init__(self, url="http://127.0.0.1:8420", model=None, timeout=60.0, headers=None):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout
        self.headers = {"content-type": "application/json", **(headers or {})}
        try:
            import httpx
            self._http = httpx.Client(timeout=timeout, headers=self.headers)
        except ImportError:
            self._http = None

    def __repr__(self):
        return f'<horopter.client.Client "{self.url}">'

    def _call(self, method, path, body=None):
        if self._http is not None:
            r = self._http.request(method, self.url + path, json=body)
            status, text = r.status_code, r.text
        else:
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(self.url + path, data=data, headers=self.headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    status, text = r.status, r.read().decode()
            except urllib.error.HTTPError as e:
                status, text = e.code, e.read().decode()
        try:
            out = json.loads(text)
        except ValueError:
            out = {"detail": text}
        if status >= 400:
            raise HoropterError(status, out.get("detail", out) if isinstance(out, dict) else out)
        return out

    def decide(self, state, questions=None, fields=None, model=None, evidence=None, route="horopter", **extra):
        """Questions and/or fields (Clairic types) about one state.
        questions: a list of Noul / Choice / Score, or {id: one of them} -> Decisions; or JSON questions (Jev types), or
        fields alone -> the response dict.
        evidence: None | "chosen" | "all" | {"mode": ..., "threshold": ...}. route: horopter | systemone | clairic."""
        questions, objs = wire_questions(questions, fields)
        body = build_request(state, questions, fields, model or self.model, evidence, **extra)
        out = self._call("POST", ROUTES[route], body)
        return out if objs is None else Decisions(out, objs, fields)

    def request(self, body, route="horopter"):
        """Send a request body as is (any format the server accepts)."""
        return self._call("POST", ROUTES.get(route, route), body)

    def tokenize(self, state, model=None):
        """The state as the model reads it: state_text, state_tokens, limit, truncated, read_chars, offsets, state_id."""
        body = {"state": state, **({"model": model or self.model} if (model or self.model) else {})}
        return self._call("POST", "/v1/tokenize", body)

    def put_state(self, state, model=None, allow_truncation=False):
        """Encode a state now, before there are questions: decide() on the same state then takes only the question time.
        -> state_id, state_tokens, cached, slots"""
        body = {"state": state, "allow_truncation": allow_truncation,
                **({"model": model or self.model} if (model or self.model) else {})}
        return self._call("POST", "/v1/state", body)

    def models(self):
        return self._call("GET", "/v1/models")["models"]

    def health(self):
        return self._call("GET", "/healthz")

    def close(self):
        if self._http is not None:
            self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Local:
    """The same interface over a model in this process (horopter.local). Needs the torch backend."""

    def __init__(self, service, model=None, name=None):
        self.service, self.model, self.name = service, model, name or service.st.name

    def __repr__(self):
        return f'<horopter.client.Local "{self.name}">'

    def decide(self, state, questions=None, fields=None, model=None, evidence=None, route="horopter", **extra):
        """As Client.decide."""
        from .service import ServiceError
        questions, objs = wire_questions(questions, fields)
        body = build_request(state, questions, fields, model or self.model, evidence, **extra)
        try:
            out = self.service.decide(body, clairic=route == "clairic")
        except ServiceError as e:
            raise HoropterError(e.status, e.detail) from None
        out = json.loads(json.dumps(out))        # plain JSON types, exactly what the server would send
        return out if objs is None else Decisions(out, objs, fields)

    def request(self, body, route="horopter"):
        from .service import ServiceError
        try:
            return json.loads(json.dumps(self.service.decide(body, clairic=route == "clairic")))
        except ServiceError as e:
            raise HoropterError(e.status, e.detail) from None

    def tokenize(self, state, model=None):
        from .service import ServiceError
        try:
            return self.service.tokenize({"state": state, **({"model": model or self.model} if (model or self.model)
                                                               else {})})
        except ServiceError as e:
            raise HoropterError(e.status, e.detail) from None

    def put_state(self, state, model=None, allow_truncation=False):
        from .service import ServiceError
        try:
            return self.service.put_state({"state": state, "allow_truncation": allow_truncation,
                                           **({"model": model or self.model} if (model or self.model) else {})})
        except ServiceError as e:
            raise HoropterError(e.status, e.detail) from None

    def models(self):
        return self.service.models()["models"]

    def health(self):
        return self.service.health()

    def close(self):
        if self.service.fast is not None:
            self.service.fast.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
