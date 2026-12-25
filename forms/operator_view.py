"""e-Mitra Operator View: a verified data sheet the operator can type from quickly.

Fields follow the usual order of e-Mitra / scheme portal application forms.
Aadhaar and bank numbers only ever appear masked (last 4 digits).
"""
from __future__ import annotations

import io
import json
import logging
from typing import Any

from eligibility.labels import display_value, doc_label
from eligibility.rules import derive_profile
from privacy import scrub

log = logging.getLogger(__name__)

# (field_key, label_en, label_hi) in typical portal-form order.
SHEET_FIELDS: list[tuple[str, str, str]] = [
    ("name", "Applicant name", "आवेदक का नाम"),
    ("gender", "Gender", "लिंग"),
    ("age", "Age (years)", "उम्र (वर्ष)"),
    ("marital_status", "Marital status", "वैवाहिक स्थिति"),
    ("category", "Category", "वर्ग"),
    ("state", "State", "राज्य"),
    ("district", "District", "जिला"),
    ("aadhaar_last4", "Aadhaar number (masked)", "आधार संख्या (छिपी हुई)"),
    ("has_jan_aadhaar", "Jan Aadhaar card", "जन आधार कार्ड"),
    ("bpl", "BPL / NFSA ration card", "बीपीएल / NFSA राशन कार्ड"),
    ("occupation", "Occupation", "व्यवसाय"),
    ("income_annual", "Annual family income (₹)", "वार्षिक पारिवारिक आय (₹)"),
    ("land_acres", "Land holding (acres)", "जमीन (एकड़)"),
    ("family_size", "Family members", "परिवार के सदस्य"),
    ("children_count", "Children under 18", "18 से कम उम्र के बच्चे"),
    ("disability", "Disability 40%+", "दिव्यांगता 40%+"),
    ("caring_for_orphan", "Caring for an orphan", "अनाथ बच्चे की देखभाल"),
    ("is_govt_employee", "Govt. employee / pensioner in family", "परिवार में सरकारी कर्मचारी / पेंशनर"),
    ("is_income_tax_payer", "Income-tax payer in family", "परिवार में आयकर दाता"),
    ("bank_account_last4", "Bank account (masked)", "बैंक खाता (छिपा हुआ)"),
    ("documents", "Documents with citizen", "नागरिक के पास दस्तावेज़"),
]

# Only these go into the QR code - never Aadhaar / bank digits.
QR_FIELDS: dict[str, str] = {
    "name": "n", "age": "a", "gender": "g", "marital_status": "m", "category": "c", "state": "s",
    "district": "d", "occupation": "o", "income_annual": "i", "land_acres": "l", "family_size": "f",
    "children_count": "k", "bpl": "b", "has_jan_aadhaar": "j", "disability": "x", "documents": "docs",
}


def _value(key: str, profile: dict[str, Any]) -> str:
    value = profile.get(key)
    if key == "documents":
        return ", ".join(doc_label(d, "en") for d in value) if value else ""
    if key == "income_annual" and isinstance(value, (int, float)):
        return f"{value:,.0f}"
    if key == "name":
        return str(value or "")
    return display_value(key, value, "en")


def build_operator_sheet(profile: dict[str, Any]) -> list[dict[str, str]]:
    """Ordered rows {label_en, label_hi, value, field_key}; unknown values are ''."""
    p = derive_profile(profile or {})
    if not p.get("documents"):
        p.pop("documents", None)
    rows = [
        {"label_en": en, "label_hi": hi, "value": _value(key, p), "field_key": key}
        for key, en, hi in SHEET_FIELDS
    ]
    return scrub(rows)


def qr_payload(profile_subset: dict[str, Any]) -> str:
    """Compact JSON of the allow-listed, non-sensitive fields."""
    data: dict[str, Any] = {"v": 1}
    for key, short in QR_FIELDS.items():
        value = (profile_subset or {}).get(key)
        if value in (None, "", []):
            continue
        data[short] = value
    return json.dumps(scrub(data), ensure_ascii=False, separators=(",", ":"))


def generate_qr(profile_subset: dict[str, Any]) -> bytes | None:
    """PNG bytes of a QR code for qr_payload(); None if the `qrcode` package is unavailable."""
    try:
        import qrcode
    except ImportError:
        log.warning("qrcode package not installed - QR code unavailable")
        return None
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=6, border=2)
    qr.add_data(qr_payload(profile_subset))
    qr.make(fit=True)
    buf = io.BytesIO()
    qr.make_image().save(buf)
    return buf.getvalue()
