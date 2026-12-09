# SPDX-License-Identifier: MIT
"""E43 categories: what to generate, how to ask, and how to validate / extract a typed value (regex)."""
import os
import re
import unicodedata
from pathlib import Path

# Data directory of the extract recipe (high.jsonl, low.jsonl, punct_*.jsonl, ha_*.jsonl, results/). Not shipped.
DATA = Path(os.environ.get("HOROPTER_EXTRACT_DATA") or Path(os.environ.get("HOROPTER_DATA", ".")) / "data/v3/extract")

_MAP = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-", "\u00a0": " ",
                      "\u202f": " ", "\u2009": " ", "\u2007": " ", "\u200b": ""})


def clean(t):
    """Unicode look-alikes (non-breaking hyphens and spaces, en dashes) -> ASCII; NFC. Applied to generated text and
    values before checking, and to model spans before extraction."""
    return unicodedata.normalize("NFC", t or "").translate(_MAP)

# name -> (generation description, question asked of Horopter, value validator (fullmatch), extractor pattern (search))
_NAME = r"[A-Z\u00C0-\u017F][a-zA-Z'\u2019\u00C0-\u017F-]+"
_PART = r"(?:van|von|de|da|del|der|den|di|du|la|le|bin|al|dos|das|ter|ten)"
_SYM = "$€£¥₹₱₩₽₺₦₫฿₪₴₸₡"
CATS = {
    "phone_number": ("a phone number (any national or international format)", "Does the text give a phone number?",
                     r"\+?[\d][\d ()./-]{5,}\d", r"(?:\+|\b)\d[\d ()./-]{5,}\d\b|\+?\(\d[\d ()./-]{5,}\d\b"),
    "postal_address": ("a full postal address (street, number, city, postal code) on one line",
                       "Does the text give a postal address?", r".*\d.*[A-Za-z].*", None),
    "full_name": ("a person's full name (given name and family name)", "Does the text give a person's full name?",
                  rf"{_NAME}(?: (?:{_NAME}\.?|[A-Z]\.|{_PART}))*(?: {_NAME})", None),
    "given_name": ("a person's given (first) name, used together with their family name somewhere in the text; the value is the given name ONLY (one word, without the family name)",
                   "Does the text give a person's given (first) name?", _NAME, None),
    "family_name": ("a person's family name (surname), used together with their given name somewhere in the text; the value is the family name ONLY (without the given name)",
                    "Does the text give a person's family name (surname)?",
                    rf"(?:(?:{_PART}|[Vv]an|[Vv]on|[Dd]e) )*{_NAME}(?:[ -]{_NAME})?", None),
    "email": ("an email address", "Does the text give an email address?",
              r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "invoice_number": ("an invoice number (alphanumeric, may contain dashes)", "Does the text give an invoice number?",
                       r"[A-Za-z0-9][A-Za-z0-9/_-]{2,}", r"\b(?=[A-Za-z0-9/_-]*\d)[A-Za-z0-9][A-Za-z0-9/_-]{2,}\b"),
    "tracking_number": ("a parcel tracking number from a carrier", "Does the text give a parcel tracking number?",
                        r"[A-Z0-9][A-Z0-9 -]{7,}[A-Z0-9]", r"\b(?=[A-Z0-9 -]*\d)[A-Z0-9][A-Z0-9-]{7,}[A-Z0-9]\b"),
    "currency_amount": ("an amount of money with its currency (symbol or code)", "Does the text give an amount of money?",
                        rf"(?:[A-Z]{{2,3}}\s?)?[{_SYM}]?\s?-?\d[\d,.' ]*\d?(?:\s?(?:[A-Z]{{2,3}}|[{_SYM}]|Mln|million|k))?",
                        rf"(?:[{_SYM}]|\b[A-Z]{{2,3}}\b)\s?-?\d[\d,.']*\d(?:\s?\b[A-Z]{{3}}\b)?|\d[\d,.']*\s?(?:[{_SYM}]|\b[A-Z]{{2,3}}\b)"),
    "serial_number": ("a device serial number", "Does the text give a serial number?",
                      r"[A-Za-z0-9][A-Za-z0-9-]{4,}", r"\b(?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{4,}\b"),
    "ip_address": ("an IPv4 or IPv6 address", "Does the text give an IP address?",
                   r"(?:\d{1,3}\.){3}\d{1,3}|[0-9a-fA-F:]{2,}:[0-9a-fA-F:]+",
                   r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\b[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{0,4}){2,7}\b"),
    "domain_name": ("an internet domain name without protocol or path, e.g. example.co.uk",
                    "Does the text give a domain name?", r"(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}",
                    r"\b(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}\b"),
    "url_protocol": ("a URL whose protocol / scheme (e.g. https, ftp, sftp, ssh, wss) matters; the value is the scheme "
                     "only, without '://'", "Does the text give the protocol (scheme) of a URL?", r"[a-zA-Z][a-zA-Z0-9+.-]*",
                     r"\b[a-zA-Z][a-zA-Z0-9+.-]*(?=://)"),
    "date": ("a calendar date (any written format)", "Does the text give a date?", r".*\d.*", None),
    "time": ("a time of day (any format, e.g. 14:30, 2:30 pm)", "Does the text give a time of day?",
             r"\d{1,2}[:.h]\d{2}(?:[:.]\d{2})?\s?(?:[aApP]\.?[mM]\.?)?|\d{1,2}\s?[aApP]\.?[mM]\.?",
             r"\b\d{1,2}[:.h]\d{2}(?:[:.]\d{2})?(?:\s?[aApP]\.?[mM]\.?)?|\b\d{1,2}\s?[aApP]\.?[mM]\.?"),
    "url": ("a full web URL including protocol and path", "Does the text give a web address (URL)?",
            r"[a-zA-Z][a-zA-Z0-9+.-]*://\S+", r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s<>\"')\]]+"),
    "postal_code": ("a postal or ZIP code", "Does the text give a postal code?", r"[A-Za-z0-9][A-Za-z0-9 -]{1,8}[A-Za-z0-9]",
                    r"\b[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}\b|\b\d{5}(?:-\d{4})?\b|\b[A-Z]\d[A-Z] ?\d[A-Z]\d\b|\b\d{4,6}\b|\b\d{3}-\d{4}\b"),
    "iban": ("an IBAN bank account number", "Does the text give an IBAN?", r"[A-Z]{2}\d{2}[A-Z0-9 ]{10,32}",
             r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"),
    "mac_address": ("a network MAC address", "Does the text give a MAC address?",
                    r"(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}|(?:[0-9A-Fa-f]{4}\.){2}[0-9A-Fa-f]{4}",
                    r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b|\b(?:[0-9A-Fa-f]{4}\.){2}[0-9A-Fa-f]{4}\b"),
}


def valid(cat, value):
    v = (value or "").strip()
    if cat == "currency_amount" and not re.search(rf"[{_SYM}]|[A-Z]{{2,3}}", v):
        return False                                   # an amount needs its currency
    return bool(v) and re.fullmatch(CATS[cat][2], v, re.S) is not None


def norm(cat, v):
    """Comparison form: case- and space-insensitive for codes; names/addresses compare on collapsed whitespace."""
    v = re.sub(r"\s+", " ", (v or "").strip()).strip(".,;:")
    if cat in ("email", "domain_name", "url_protocol", "mac_address", "ip_address"):
        v = v.lower()
    if cat in ("iban", "tracking_number"):
        v = v.replace(" ", "").upper()
    return v
