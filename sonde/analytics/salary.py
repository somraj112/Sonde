"""Conservative pay disclosure detection and annualization without model arithmetic."""

import math
import re
from dataclasses import dataclass
from typing import Literal

from sonde.agent.search_models import JobPostingData

# Full-time-equivalent assumptions for explicit rates; never convert currencies.
FACTORS = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}
_PERIOD_PATTERNS = {
    "hour": r"\b(?:hourly|(?:per|an)\s+hour)\b|/\s*(?:hour|hr)\b",
    "day": r"\b(?:daily|(?:per|a)\s+day)\b|/\s*day\b",
    "week": r"\b(?:weekly|(?:per|a)\s+week)\b|/\s*week\b",
    "month": r"\b(?:monthly|(?:per|a)\s+month)\b|/\s*(?:month|mo)\b",
    "year": r"\b(?:annual(?:ly)?|yearly|(?:per|a)\s+(?:year|annum)|lpa)\b|/\s*(?:year|yr)\b|p\.a\.",
}
_PERIOD_ALIASES = {
    "hour": "hour",
    "hourly": "hour",
    "hr": "hour",
    "day": "day",
    "daily": "day",
    "week": "week",
    "weekly": "week",
    "month": "month",
    "monthly": "month",
    "year": "year",
    "yearly": "year",
    "annual": "year",
    "annually": "year",
    "annum": "year",
    "per annum": "year",
    "pa": "year",
    "p.a.": "year",
}
_CURRENCIES = r"(?:INR|USD|CAD|AUD|NZD|SGD|GBP|EUR|CHF|BRL|MXN|PLN|ZAR|Rs\.?|₹|£|€|\$)"
_AMOUNT = re.compile(
    rf"(?<!\w)(?P<currency>{_CURRENCIES})?\s*(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"\s*(?P<unit>lpa\b|lakhs?\b|lac\b|k\b|million\b|m\b)?",
    re.I,
)
_CURRENCY_TOKEN = re.compile(rf"(?<!\w){_CURRENCIES}(?!\w)", re.I)
_UNIT_FACTORS = {
    "k": 1000,
    "lakh": 100000,
    "lakhs": 100000,
    "lac": 100000,
    "lpa": 100000,
    "m": 1000000,
    "million": 1000000,
}
_DOLLAR_MARKETS = {"USD", "CAD", "AUD", "NZD", "SGD", "MXN"}


@dataclass(frozen=True)
class SalaryObservation:
    disclosed: bool
    annual_midpoint: float | None
    period: str | None = None
    basis: Literal["explicit_text", "provider_bounds"] | None = None


def _period(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip().casefold()
    if value in _PERIOD_ALIASES:
        return _PERIOD_ALIASES[value]
    matches = [period for period, pattern in _PERIOD_PATTERNS.items() if re.search(pattern, value)]
    return matches[0] if len(matches) == 1 else None


def _currency(token: str, local: str) -> str | None:
    token = token.upper()
    if token == "$":
        return local if local in _DOLLAR_MARKETS else None
    return {"₹": "INR", "RS": "INR", "RS.": "INR", "£": "GBP", "€": "EUR"}.get(token, token)


def _parse_quote(quote: str | None, local: str) -> SalaryObservation:
    """Accept only a simple exact numeric range or point with explicit currency and period.

    Unsupported, open-ended, conflicting or ambiguous text may disclose pay but is not
    turned into a comparable number. The caller already verified the quote is verbatim.
    """
    if not quote:
        return SalaryObservation(False, None)
    text = re.sub(r"[–—−]", "-", quote)
    amounts = list(_AMOUNT.finditer(text))
    currencies = [_currency(match.group(), local) for match in _CURRENCY_TOKEN.finditer(text)]
    for match in amounts:
        if match.group("currency"):
            currencies.append(_currency(match.group("currency"), local))
    if re.search(r"\b(?:lpa|lakhs?|lac)\b", text, re.I):
        currencies.append("INR")
    disclosed = bool(amounts and currencies)
    period = _period(text)
    if not disclosed or not period or len(amounts) not in (1, 2) or set(currencies) != {local}:
        return SalaryObservation(disclosed, None)
    if re.search(r"\b(?:up\s+to|from|starting|minimum|maximum|at\s+least)\b", text, re.I):
        # "from X to Y" is a closed range, but a lone lower/upper bound is not a midpoint.
        if len(amounts) != 2:
            return SalaryObservation(True, None)
    if len(amounts) == 2:
        connector = text[amounts[0].end() : amounts[1].start()].strip().casefold()
        if connector not in ("-", "to", "and"):
            return SalaryObservation(True, None)
    units = [(match.group("unit") or "").casefold() for match in amounts]
    # Shared suffix, e.g. £30-40k or 6-10 LPA. Never propagate an explicit conflicting unit.
    if len(units) == 2 and not units[0] and units[1]:
        units[0] = units[1]
    values = [
        float(match.group("number").replace(",", "")) * _UNIT_FACTORS.get(unit, 1)
        for match, unit in zip(amounts, units, strict=True)
    ]
    if any(not math.isfinite(value) or value <= 0 for value in values) or values != sorted(values):
        return SalaryObservation(True, None)
    midpoint = (sum(values) / len(values)) * FACTORS[period]
    return (
        SalaryObservation(True, midpoint, period, "explicit_text")
        if math.isfinite(midpoint)
        else SalaryObservation(True, None)
    )


def observe_salary(job: JobPostingData, quote: str | None, currency: str) -> SalaryObservation:
    """Use explicit text or documented, non-predicted provider bounds, never assumed periods."""
    text = _parse_quote(quote, currency)
    lower, upper = job["salary_min"], job["salary_max"]
    provider_disclosed = job["salary_is_predicted"] is False and (
        lower is not None or upper is not None
    )
    disclosed = text.disclosed or provider_disclosed
    if job["contract_time"] == "part_time":
        return SalaryObservation(disclosed, None)
    if text.annual_midpoint is not None:
        return text
    # An explicit quote in an incompatible currency or unknown format is not overridden.
    if text.disclosed:
        return SalaryObservation(True, None)
    period = _period(job.get("salary_period"))
    if (
        provider_disclosed
        and job["currency"] == currency
        and period
        and lower is not None
        and upper is not None
        and 0 < lower <= upper
    ):
        midpoint = ((lower + upper) / 2) * FACTORS[period]
        if math.isfinite(midpoint):
            return SalaryObservation(True, midpoint, period, "provider_bounds")
    return SalaryObservation(disclosed, None)
