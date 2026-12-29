"""Field eligibility and machine-readable evidence for overview audits."""

from dataclasses import dataclass

EV_FIELDS = frozenset({"EnterpriseValue", "EVToEBITDA", "EVToRevenue"})


@dataclass(frozen=True)
class Evidence:
    source: str
    source_field: str = ""
    filing_date: str | None = None
    period_end: str | None = None
    observation_date: str | None = None
    available_at: str | None = None
    transformation: str = ""
    validation_status: str = ""
    missing_reason: str = ""


def classify(reason):
    """Classify a single source's finding separately from the field's disposition."""
    message = reason.casefold()
    if (
        "http 401" in message
        or "missing api key" in message
        or "missing sharadar_api_key" in message
    ):
        return "authentication"
    if any(status in message for status in ("http 402", "http 403")):
        return "permission"
    if "http" in message or any(
        word in message
        for word in ("timeout", "connectionerror", "invalid response", "incomplete response")
    ):
        return "request_failed"
    if any(
        word in message
        for word in ("permaticker", "mapping", "ticker mismatch", "verified listing")
    ):
        return "mapping_failed"
    if message.startswith("not applicable:"):
        return "not_applicable"
    if message.startswith("definition:"):
        return "definition_mismatch"
    if any(word in message for word in ("pit:", "future", "cutoff", "lastupdated")):
        return "pit_unverified"
    if message.startswith("empty:") or "no value for" in message:
        return "missing_data"
    return "unresolved"


def not_applicable(sec):
    """Identify economic constraints from the filing classification and available statement."""
    sic = sec.sic or ""
    reasons = {}
    if "6000" <= sic <= "6399":
        # Deposits, funding and invested assets are operating balances for
        # banks/lenders and insurance underwriters. Preserve their income metrics.
        reasons.update(
            dict.fromkeys(
                EV_FIELDS,
                "Not applicable: financial operating funding/investments are not ordinary net debt",
            )
        )
    if "6000" <= sic <= "6199":
        for field in ("GrossProfitTTM", "EBITDA"):
            if field not in sec.values:
                reasons[field] = (
                    "Not applicable: lender statement uses net interest and noninterest income"
                )
    for field in ("EBITDA", "RevenueTTM"):
        value = sec.values.get(field)
        if value is not None and value <= 0:
            metric = {"EBITDA": "EVToEBITDA", "RevenueTTM": "EVToRevenue"}[field]
            reasons.setdefault(metric, f"Not applicable: nonpositive {field}")
    # A class mismatch or unknown share basis takes precedence over a pooled EPS sign.
    eps = sec.values.get("DilutedEPSTTM") if sec.single_common_class is True else sec.class_eps[0]
    if eps is not None and eps <= 0:
        reasons.update(
            dict.fromkeys(
                ("PERatio", "TrailingPE"),
                "Not applicable: nonpositive listed-class diluted EPS",
            )
        )
    return reasons
