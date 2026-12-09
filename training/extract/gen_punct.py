# SPDX-License-Identifier: MIT
"""E56: free-text values with inner punctuation (file names, version tags, handles, URLs, emails, paths, host names,
package names), programmatic (no LLM: the E43 generator's LFM endpoints are the Xaviers, which are off limits).

    python training/extract/gen_punct.py   -> $HOROPTER_EXTRACT_DATA/punct_{train,dev,test}.jsonl

Rows have the E43 high.jsonl shape (id, cat, state, value, present, question, kind, problems, decoy) plus `split`,
`field` (the served field spec the question came from, or null for E43-style generic questions) and `group`.

Generalisation guard: train/dev and test use DISJOINT word pools, sentence frames, filler sentences and field
instructions, so the test slice measures "keeps inner punctuation on new values in new contexts", not memorisation.

Row groups:
  present       one value of the kind (plus distractor values of OTHER kinds); question generic or field-style
  decoy         two values of the same kind in different roles; the question names one role (the other is a negative)
  absent        a kind that is not in the text (answer false, no support)
  hard_absent   (test only, reported, never trained) the asked role is missing while the other role's value is there
Value contexts are varied on purpose: followed by a sentence-final '.', ',', ')', '"', ';', a line end, or the end of
the text, so the boundary punctuation is a negative right next to positive inner punctuation.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))       # the horopter package
sys.path.insert(0, str(HERE.parent))           # training/ (train_evidence)
from cats import DATA  # noqa: E402
from horopter.fields import field_question  # noqa: E402

# ------------------------------------------------------------------ word pools (A = train/dev, B = test; disjoint)
POOL = {
    "A": dict(
        words=["quarterly", "report", "final", "draft", "budget", "invoice", "summary", "minutes", "roadmap", "audit",
               "payroll", "backup", "export", "notes", "client", "sales", "forecast", "survey", "results", "contract",
               "scan", "photo", "design", "spec", "review", "release", "metrics", "inventory", "staff", "tax"],
        first=["jane", "omar", "li", "priya", "tom", "ana", "kofi", "maria", "sven", "yuki", "lucas", "fatima", "ivan",
               "chloe", "raj"],
        last=["doe", "khan", "wei", "patel", "brown", "silva", "mensah", "garcia", "berg", "sato", "martin", "ali",
              "petrov", "dubois", "singh"],
        orgs=["acme", "northwind", "globex", "initech", "umbrella", "contoso", "fabrikam", "vandelay", "hooli",
              "stark", "wayne", "tyrell"],
        subs=["docs", "api", "files", "portal", "status", "cdn", "mail", "dev", "intranet", "shop"],
        tlds=["com", "co.uk", "io", "org", "net", "de", "com.au", "ca", "fr", "co.jp"],
        exts=["pdf", "docx", "xlsx", "csv", "tar.gz", "json", "png", "log", "zip", "pptx"],
        dirs=["var", "home", "srv", "data", "etc", "opt", "projects", "shared", "reports", "tmp"],
        regions=["eu-west", "us-east", "ap-south", "eu-central"],
    ),
    "B": dict(
        words=["annual", "statement", "approved", "revised", "ledger", "agenda", "proposal", "receipt", "schedule",
               "checklist", "handbook", "dataset", "slides", "estimate", "memo", "timesheet", "catalog", "brief",
               "transcript", "manifest", "offer", "plan", "claim", "order", "letter", "chart", "archive", "profile"],
        first=["nina", "pedro", "aiko", "felix", "zara", "noah", "leila", "marek", "ines", "dev", "hana", "oscar"],
        last=["ruiz", "tanaka", "novak", "osei", "lindqvist", "moreau", "costa", "kowalski", "haddad", "reyes",
              "fischer", "nakamura"],
        orgs=["zenith", "bluepeak", "orbitron", "quantica", "redwood", "silverline", "lumora", "kestrel", "novacorp",
              "halcyon"],
        subs=["help", "assets", "download", "wiki", "support", "beta", "static", "billing"],
        tlds=["net", "eu", "dev", "co.nz", "es", "it", "com.br", "ch", "app"],
        exts=["odt", "xls", "txt", "mp4", "7z", "yaml", "jpg", "bak", "md", "ods", "tar.bz2"],
        dirs=["usr", "mnt", "backups", "media", "logs", "work", "archive", "exports"],
        regions=["sa-east", "ca-central", "me-south", "af-north"],
    ),
}


def v_file(p, r):
    ws = r.sample(p["words"], r.choice([2, 3, 3, 4]))
    sep = r.choice([".", ".", "_", "-"])
    stem = sep.join(ws)
    if r.random() < 0.3:
        stem += r.choice(["_v", ".v", "-v", "."]) + f"{r.randint(1, 9)}" + (f".{r.randint(0, 9)}" if r.random() < 0.5 else "")
    if r.random() < 0.2:
        stem = r.choice(["IMG", "DOC", "SCAN", "Q3", "FY26", "2026"]) + r.choice(["_", "-", "."]) + stem
    return f"{stem}.{r.choice(p['exts'])}"


def v_version(p, r):
    a, b, c, d = r.randint(0, 12), r.randint(0, 30), r.randint(0, 40), r.randint(1, 9)
    return r.choice([f"v{a}.{b}.{c}", f"{a}.{b}.{c}", f"{a}.{b}.{c}-rc.{d}", f"v{a}.{b}", f"{a}.{b}.{c}.{r.randint(100, 9999)}",
                     f"{a}.{b}.{c}b{d}", f"release-2026.{r.randint(1, 12):02d}", f"v{a}.{b}.{c}-beta.{d}"])


def v_handle(p, r):
    f, l = r.choice(p["first"]), r.choice(p["last"])
    return r.choice([f"@{f}.{l}", f"@{f}_{l}{r.randint(1, 99)}", f"@{f}.{l}.{r.randint(1, 99)}", f"@{l}.{r.choice(p['orgs'])}",
                     f"@{f[0]}.{l}"])


def host(p, r, sub=True):
    h = f"{r.choice(p['orgs'])}.{r.choice(p['tlds'])}"
    return f"{r.choice(p['subs'])}.{h}" if sub else h


def v_url(p, r):
    path = "/".join(r.sample(p["words"], r.randint(1, 2)))
    tail = r.choice(["", f"/{r.choice(p['words'])}.html", f"/v{r.randint(1, 5)}.{r.randint(0, 9)}/index.html",
                     f"?id={r.randint(100, 99999)}", f"/{r.choice(p['words'])}.{r.choice(p['exts'])}"])
    return f"{r.choice(['https', 'https', 'http'])}://{host(p, r, r.random() < 0.7)}/{path}{tail}"


def v_email(p, r):
    f, l = r.choice(p["first"]), r.choice(p["last"])
    local = r.choice([f"{f}.{l}", f"{f[0]}.{l}", f"{f}.{l}.{r.randint(1, 9)}", r.choice(p["subs"]) + "." + r.choice(p["words"])])
    return f"{local}@{host(p, r, r.random() < 0.5)}"


def v_path(p, r):
    ds = r.sample(p["dirs"], r.randint(2, 3))
    fn = f"{r.choice(p['words'])}.{r.choice(p['exts'] + ['conf', 'ini', 'log.1'])}"
    if r.random() < 0.3:
        return "C:\\" + "\\".join(d.capitalize() for d in ds) + "\\" + fn
    return r.choice(["/", "~/", "./"]) + "/".join(ds) + "/" + fn


def v_hostname(p, r):
    return r.choice([f"{r.choice(p['subs'])}.{r.choice(p['regions'])}.{host(p, r, False)}",
                     f"{r.choice(p['subs'])}{r.randint(1, 9)}.{host(p, r, False)}", host(p, r, True)])


def v_package(p, r):
    o, ws = r.choice(p["orgs"]), r.sample(p["words"], 2)
    return r.choice([f"com.{o}.{ws[0]}.{ws[1]}", f"org.{o}.{ws[0]}", f"{o}.{ws[0]}.{ws[1]}", f"{o}-{ws[0]}.{ws[1]}"])


VALUE = {"file_name": v_file, "version": v_version, "handle": v_handle, "url": v_url, "email": v_email,
         "path": v_path, "hostname": v_hostname, "package": v_package}

# kind -> generic E43-style question, and two roles: role -> (field name, [instructions A], [instructions B], [frames A], [frames B])
GENERIC = {"file_name": "Does the text give a file name?", "version": "Does the text give a version number?",
           "handle": "Does the text give a social media handle or username?", "url": "Does the text give a web address (URL)?",
           "email": "Does the text give an email address?", "path": "Does the text give a file path?",
           "hostname": "Does the text give a server host name?", "package": "Does the text give a software package name?"}
ROLES = {
    "file_name": {
        "attached": ("attachment", ["The attached document", "The name of the attached file", "The attachment"],
                     ["The file that was sent", "The document attached to the message"],
                     ["the draft is attached as {v}", "I have attached {v} for your review", "please find {v} attached",
                      "the attachment ({v}) contains the figures", "attached: {v}"],
                     ["you will find {v} enclosed with this note", "the file I sent you is {v}",
                      "enclosed is \"{v}\" as discussed"]),
        "deleted": ("deleted_file", ["The file that was deleted", "The deleted file"], ["The file that was removed"],
                    ["the old copy {v} was deleted from the drive", "I removed {v} because it was outdated",
                     "{v} has been deleted"],
                    ["the cleanup job purged {v} last night", "we got rid of {v} since it was a duplicate"]),
    },
    "version": {
        "current": ("version", ["The current version", "The release version", "The version number"],
                    ["The version now in production", "The latest release"],
                    ["we are now running {v}", "the release {v} went out this morning", "current version: {v}",
                     "please upgrade to {v}"],
                    ["production has been on {v} since Monday", "the newest build is tagged {v}"]),
        "previous": ("previous_version", ["The previous version", "The old version"], ["The version it replaced"],
                     ["the previous version ({v}) is no longer supported", "we rolled back from {v}",
                      "{v} is deprecated"],
                     ["support for {v} ended last quarter", "the build before that was {v}"]),
    },
    "handle": {
        "author": ("author_handle", ["The author's handle", "The username of the author"], ["The poster's username"],
                   ["posted by {v}", "the article was written by {v}", "author: {v}", "thanks to {v} for the write-up"],
                   ["this thread was started by {v}", "credit for the original post goes to {v}"]),
        "reviewer": ("reviewer_handle", ["The reviewer's handle", "The username of the reviewer"], ["The approver's username"],
                     ["reviewed and approved by {v}", "{v} left review comments", "reviewer: {v}"],
                     ["the change was signed off by {v}", "final approval came from {v}"]),
    },
    "url": {
        "download": ("download_link", ["The download link", "The link to download the file"], ["The download address"],
                     ["you can download it from {v}", "download link: {v}", "the installer is at {v}"],
                     ["grab the package from {v}", "the build can be fetched at {v}"]),
        "docs": ("docs_link", ["The documentation link", "The link to the docs"], ["The address of the manual"],
                 ["the documentation lives at {v}", "see the docs at {v} for details", "docs: {v}"],
                 ["the user manual is published at {v}", "the guide can be read at {v}"]),
    },
    "email": {
        "support": ("support_email", ["The support email address", "The email for support questions"],
                    ["The helpdesk address"],
                    ["questions to {v} please", "contact support at {v}", "support: {v}", "write to {v} if anything breaks"],
                    ["the helpdesk can be reached at {v}", "problems should be reported to {v}"]),
        "billing": ("billing_email", ["The billing email address", "The email for invoices"], ["The accounts address"],
                    ["send invoices to {v}", "billing questions go to {v}", "billing: {v}"],
                    ["the finance team reads {v}", "remittance advice should be mailed to {v}"]),
    },
    "path": {
        "log": ("log_path", ["The log file path", "The path of the log file"], ["Where the logs are written"],
                ["errors are written to {v}", "check the log at {v}", "log file: {v}"],
                ["the service appends its output to {v}", "the crash trace ended up in {v}"]),
        "config": ("config_path", ["The config file path", "The location of the configuration file"],
                   ["Where the settings file is"],
                   ["the settings are read from {v}", "edit {v} and restart", "config: {v}"],
                   ["the daemon loads its options from {v}", "change the value in {v}"]),
    },
    "hostname": {
        "primary": ("server", ["The server hostname", "The primary server's host name"], ["The main host"],
                    ["the app is served from {v}", "connect to {v} on port 443", "primary host: {v}"],
                    ["traffic is routed to {v} by default", "the main node is {v}"]),
        "backup": ("backup_server", ["The backup server's host name", "The failover host"], ["The standby host"],
                   ["the failover node is {v}", "backups are copied to {v}", "standby: {v}"],
                   ["if the main node fails, use {v}", "replicas sync nightly to {v}"]),
    },
    "package": {
        "main": ("package", ["The package name", "The software package"], ["The library that needs updating"],
                 ["the bug is in {v}", "import {v} before calling it", "package: {v}"],
                 ["the stack trace points into {v}", "the fix touches {v}"]),
        "dep": ("dependency", ["The dependency that was added", "The new dependency"], ["The library added as a requirement"],
                ["we added {v} as a dependency", "the build now requires {v}", "new dependency: {v}"],
                ["the lockfile now pins {v}", "{v} was added to the requirements"]),
    },
}
FILLER = {
    "A": ["Thanks for your patience.", "Let me know if you have any questions.", "The meeting is moved to Thursday.",
          "Please reply by end of day.", "We will follow up next week.", "Best regards, the operations team.",
          "This is an automated message.", "The office is closed on Friday.", "Ticket status: open.",
          "All times are in UTC.", "See you at the review.", "Our records were updated yesterday."],
    "B": ["Have a good weekend.", "No action is needed on your side.", "The deadline was extended by two days.",
          "Kind regards, the IT desk.", "Reply STOP to unsubscribe.", "Lunch will be provided.",
          "This notice is for information only.", "Feel free to forward this."],
}
OPEN = {"A": ["Hi team,", "Hello,", "Update:", "Dear customer,", "FYI:", ""],
        "B": ["Good morning all,", "Hey,", "Notice:", "Dear colleague,", ""]}
ENDS = [". ", ". ", ". ", ", and that is all. ", ";\n", ".\n", " (see above). ", "!\n", "\n", "? "]


def render_value_sentence(frame, v, r):
    """Frame + value + varied trailing punctuation; returns (sentence, char offset of v)."""
    s = frame[0].upper() + frame[1:] if frame else frame
    i = s.index("{v}")
    out = s.replace("{v}", v)
    tail = r.choice(ENDS)
    if out.endswith(v) or out.endswith(v + "\"") or out.endswith(v + ")"):
        out += tail
    else:
        out += r.choice([". ", ".\n", "; "])
    return out, i


def make_doc(parts, r, pool):
    """parts: [(sentence, value, value_offset_in_sentence or None)] -> (text, {value: start})."""
    sents = list(parts) + [(f, None, None) for f in r.sample(FILLER[pool], r.randint(1, 3))]
    head = sents[:1] if r.random() < 0.5 else []
    rest = sents[len(head):]
    r.shuffle(rest)
    order = head + rest
    if r.random() < 0.2:                   # a value sentence last, with no trailing punctuation (end of the text)
        vi = [j for j, x in enumerate(order) if x[1] is not None]
        j = r.choice(vi)
        s, v, i = order.pop(j)
        order.append((s[:i + len(v)], v, i))
    text = (r.choice(OPEN[pool]) + " ").lstrip()
    pos = {}
    for s, v, i in order:
        if v is not None:
            pos[v] = len(text) + i
        text += s if s.endswith((" ", "\n")) else s + " "
    return text.rstrip(), pos


def question_for(kind, role, pool, r, generic_ok):
    if generic_ok and r.random() < 0.35:
        return {"type": "noul", "instructions": GENERIC[kind]}, None
    name, insA, insB = ROLES[kind][role][0], ROLES[kind][role][1], ROLES[kind][role][2]
    ins = r.choice(insA if pool == "A" else insB)
    spec = {"type": "text", "instructions": ins}
    if r.random() < 0.15:
        spec = {"type": "text"}            # field name only
    return field_question(name, spec), {"name": name, **spec}


def frames(kind, role, pool):
    return ROLES[kind][role][3] if pool == "A" else ROLES[kind][role][4]


def build(split, n_docs, seed):
    r = random.Random(seed)
    pool = "B" if split == "test" else "A"
    p = POOL[pool]
    rows, kinds = [], list(ROLES)
    for d in range(n_docs):
        kind = kinds[d % len(kinds)]
        roles = list(ROLES[kind])
        role, other = (roles if r.random() < 0.5 else roles[::-1])
        mode = r.choices(["present", "decoy"], [0.75, 0.25])[0]
        v = VALUE[kind](p, r)
        parts, vals = [], {"v": v}
        s, i = render_value_sentence(r.choice(frames(kind, role, pool)), v, r)
        parts.append((s, v, i))
        if mode == "decoy":
            dv = VALUE[kind](p, r)
            while dv == v or dv in v or v in dv:
                dv = VALUE[kind](p, r)
            s2, i2 = render_value_sentence(r.choice(frames(kind, other, pool)), dv, r)
            parts.append((s2, dv, i2))
            vals["d"] = dv
        for ok in r.sample([k for k in kinds if k != kind], r.choice([0, 1, 1, 2])):   # distractors of other kinds
            ov = VALUE[ok](p, r)
            if v in ov or ov in v:
                continue
            orole = r.choice(list(ROLES[ok]))
            s3, i3 = render_value_sentence(r.choice(frames(ok, orole, pool)), ov, r)
            parts.append((s3, ov, i3))
            vals.setdefault("others", []).append((ok, ov))
        text, pos = make_doc(parts, r, pool)
        if text.count(v) != 1:
            continue
        doc = f"punct-{split}-{d:05d}"
        q, field = question_for(kind, role, pool, r, generic_ok=(mode == "present"))
        rows.append({"id": doc, "cat": f"ft_{kind}", "state": text, "value": v, "present": True, "question": q,
                     "field": field, "kind": "decoy" if mode == "decoy" else "generated", "group": mode,
                     "decoy": vals.get("d"), "problems": [], "split": split})
        absent_kinds = [k for k in kinds if k != kind and k not in {o for o, _ in vals.get("others", [])}]
        if absent_kinds and r.random() < 0.35:
            ak = r.choice(absent_kinds)
            q2, f2 = question_for(ak, r.choice(list(ROLES[ak])), pool, r, generic_ok=True)
            rows.append({"id": doc + "-absent", "cat": f"ft_{ak}", "state": text, "value": None, "present": False,
                         "question": q2, "field": f2, "kind": "absent", "group": "absent", "problems": [], "split": split})
        if split == "test" and mode == "present" and r.random() < 0.3:      # reported only, never trained
            q3, f3 = question_for(kind, other, pool, r, generic_ok=False)
            rows.append({"id": doc + "-hardabsent", "cat": f"ft_{kind}", "state": text, "value": None, "present": False,
                         "question": q3, "field": f3, "kind": "absent", "group": "hard_absent", "other_value": v,
                         "problems": [], "split": split})
    return rows


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for split, n, seed in (("train", 2400, 56), ("dev", 300, 57), ("test", 640, 58)):
        rows = build(split, n, seed)
        with open(DATA / f"punct_{split}.jsonl", "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
        from collections import Counter
        print(split, len(rows), dict(Counter(x["group"] for x in rows)))
    # the ROADMAP / tests/test_fields_model.py example, kept as named cases (test only)
    state = ("Hi team, the draft is attached as quarterly.report.final.pdf. Questions to support@homecomfi.toronto.ca "
             "please, or call 0161 496 0000. The total due is $1,240.50 by 14 November 2026.")
    ex = []
    for k, name, ins, v in (("file_name", "file", "The attached document", "quarterly.report.final.pdf"),
                            ("file_name", "file_name", "The file name", "quarterly.report.final.pdf"),
                            ("email", "email", "The support email address", "support@homecomfi.toronto.ca")):
        spec = {"type": "text", "instructions": ins}
        ex.append({"id": f"example-{name}", "cat": f"ft_{k}", "state": state, "value": v, "present": True,
                   "question": field_question(name, spec), "field": {"name": name, **spec}, "kind": "generated",
                   "group": "example", "decoy": None, "problems": [], "split": "test"})
    with open(DATA / "punct_example.jsonl", "w") as f:
        for x in ex:
            f.write(json.dumps(x) + "\n")


if __name__ == "__main__":
    main()
