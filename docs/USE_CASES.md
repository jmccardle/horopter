# Use cases

Horopter is strongest as a fast, local atomic verifier and extractor over a cached document. These examples use the Python API of 0.0.8 and later (`horopter.local(...)` or `horopter.connect(...)`).

## 1. Grounded verification with evidence spans

Ask whether a source document supports a claim and return whole-word character spans for auditing or UI highlighting. Load the `evidence` adapter for stronger span localization on general text.

```python
import horopter
from horopter import Noul

h = horopter.local("jmccardle/horopter-0.4B", adapters=["evidence"])

doc = (
    "Warranty coverage lasts 24 months from the purchase date and covers "
    "manufacturing defects. Accidental drop damage is excluded."
)
claim = "the warranty covers accidental drops within two years"

d = h.decide(doc, {"supported": Noul(f"Does the text establish that {claim}?")}, evidence="chosen")
ans = d["supported"]

print(f"yes={ans.noul:.2f}  support={ans.support:.2f}  refute={ans.refute:.2f}")
for sp in ans.evidence:
    print(f"  {sp.role:7s} [{sp.start}:{sp.end}] ({sp.weight:.2f}): {sp.text!r}")
```

Spans point to the words that support or refute the chosen option. With `--adapters evidence`, those spans come from the specialist `evidence` adapter over the same cached state rather than the answering weights; treat them as retrieved citations for the claim, not a causal trace of the classifier's internal path.

## 2. Typed field extraction alongside decisions

Horopter extracts typed fields (`text`, `number`, `date`, `time`, `datetime`, `duration`, `list`) over the same cached state using its evidence head ("regex proposes, evidence disposes"). Load the `extract` adapter for best exact-match recall and missing-field detection (`p_null`).

```python
import horopter
from horopter import Choice, Noul

h = horopter.local("jmccardle/horopter-0.4B", adapters=["extract"])

invoice = (
    "Invoice INV-2291 from Northwind Supplies. Issued September 2, 2026. "
    "Payment is due within 30 days. Total due: $1,080.00. "
    "Questions? Contact Dana Ruiz at billing@northwind.example."
)

d = h.decide(
    invoice,
    questions={
        "has_po": Noul("Does the invoice reference a purchase order?"),
        "team": Choice("Which team should handle this?", ["billing", "shipping", "legal"]),
    },
    fields={
        "invoice_number": {"type": "text", "instructions": "The invoice number"},
        "issue_date": {"type": "date", "instructions": "The date the invoice was issued"},
        "total": {"type": "number", "instructions": "The total amount due", "decimals": 2},
        "payment_terms": {"type": "duration", "unit": "days", "instructions": "How long the customer has to pay"},
        "po_number": {"type": "text", "instructions": "The purchase order (PO) number"},
    },
    reference_date="2026-10-22",
)

print(d["team"].choice, d["has_po"].noul)
print(d["invoice_number"].value, d["issue_date"].value, d["total"].value, d["payment_terms"].value)
print("PO missing:", d["po_number"].value is None, f"(p_null={d['po_number'].p_null:.2f})")
```

## 3. Extract-then-compute for numeric and date policy rules

Small encoders handle semantic clauses well, but numeric threshold and date comparisons are error-prone in embedding space. Ask Horopter to extract the typed values and evaluate the semantic conditions on the same cached state, then run the exact comparison in Python.

```python
import horopter
from horopter import Noul

h = horopter.local("jmccardle/horopter-0.4B", adapters=["extract"])

ticket = (
    "Customer bought a desk lamp 12 days ago for $84.50. "
    "The box is still sealed and unopened. Receipt is attached."
)

d = h.decide(
    ticket,
    questions={
        "unopened": Noul("Is the item unopened?"),
        "has_receipt": Noul("Does the customer have a receipt?"),
    },
    fields={
        "days_since_purchase": {"type": "duration", "unit": "days", "instructions": "How long ago the item was bought"},
        "amount": {"type": "number", "instructions": "The purchase price", "decimals": 2},
    },
)

days = d["days_since_purchase"].value
amount = d["amount"].value

if days is None or amount is None:
    decision = "more_info"
elif days <= 30 and amount <= 100.0 and d["unopened"].noul >= 0.5 and d["has_receipt"].noul >= 0.5:
    decision = "auto_approve"
else:
    decision = "manual_review"
```

## 4. Amortized multi-question screening on a cached state

Horopter encodes the state once without seeing any question, and caches its keys and values. Adding questions never changes the answers to earlier questions, and each extra question costs only a short pass over the cached state. Pre-encode with `put_state` when the document arrives before the questions.

```python
import horopter
from horopter import Choice, Noul, Score

h = horopter.local("jmccardle/horopter-0.4B")
document = "Your long contract, support thread, or tool log..."

# Optional: encode the state ahead of time so the decide() call pays only warm question latency.
h.put_state(document)

checks = h.decide(
    document,
    {
        "pii": Noul("Does the text contain personal contact details?"),
        "refund": Noul("Is the user asking for a refund?"),
        "escalation": Noul("Does the user threaten legal action or a chargeback?"),
        "queue": Choice("Which queue should receive this?", ["billing", "support", "trust_safety"]),
        "urgency": Score("How urgent is this request?", ["low", "normal", "high", "critical"]),
    },
)

for name in ("pii", "refund", "escalation"):
    print(name, checks[name].noul, checks[name].p_wrong)
print(checks["queue"].choice, checks["urgency"].level, checks["urgency"].score)
```

## 5. Calibrated cascade in front of a larger LLM

Every answer returns `p_wrong` (calibrated probability of error) and `relevance` (whether the state bears on the question). Answer confident items locally in milliseconds and escalate only uncertain or off-topic items to a larger decoder or a human reviewer.

```python
import horopter
from horopter import Choice

h = horopter.local("jmccardle/horopter-0.4B")


def decide_with_fallback(state, question, llm_fallback, max_p_wrong=0.20, min_relevance=0.50):
    ans = h.decide(state, [question])[0]
    if ans.relevance is not None and ans.relevance < min_relevance:
        return {"decision": None, "source": "abstained_unrelated", "p_wrong": ans.p_wrong}
    if ans.p_wrong is not None and ans.p_wrong > max_p_wrong:
        return {"decision": llm_fallback(state, question), "source": "fallback", "p_wrong": ans.p_wrong}
    return {"decision": ans.choice, "source": "horopter", "p_wrong": ans.p_wrong}


q = Choice("Which policy outcome applies?", ["approve", "deny", "escalate"])
result = decide_with_fallback(
    "Policy: approve refunds for items that arrive damaged if photos are attached. "
    "Order #4410 arrived damaged. The customer attached photos.",
    q,
    llm_fallback=lambda state, question: "escalate",
)
```

Check `max_p_wrong` on a held-out slice of your own workload: the bundled abstention head is calibrated on general QA and grounding sets, and domain-specific adapters can shift the optimal threshold.

## 6. Decomposed rule checks instead of one compound policy question

Single-pass encoders lose accuracy when a decision requires chaining two or more policy conditions and exceptions. Send each atomic rule check as an independent question in one request over the cached state, then apply the rule logic in Python.

When a case might omit a required detail, ask a 3-way `Choice` (`holds` / `fails` / `more_info`) rather than a `Noul`: the released models do not reliably report `undetermined` inside `Noul` answers.

```python
import horopter
from horopter import Choice

h = horopter.local("jmccardle/horopter-0.4B", serve="check2")

case = "The employee worked from the Austin office and submitted the expense within 14 days."
CHECK = {
    "holds": "the text establishes that this condition holds",
    "fails": "the text establishes that this condition fails",
    "more_info": "the text does not state enough to tell",
}

d = h.decide(
    case,
    {
        "timely": Choice("Was the expense submitted within 30 days?", CHECK),
        "has_receipt": Choice("Is an itemized receipt attached?", CHECK),
        "exempt": Choice("Is this expense under the $25 no-receipt exemption?", CHECK),
    },
)

# Three-valued rule: timely AND (has_receipt OR exempt)
if d["timely"].choice == "fails":
    outcome = "deny"
elif d["has_receipt"].choice == "holds" or d["exempt"].choice == "holds":
    outcome = "approve" if d["timely"].choice == "holds" else "more_info"
elif d["has_receipt"].choice == "fails" and d["exempt"].choice == "fails":
    outcome = "deny"
else:
    outcome = "more_info"
```
