"""Presentation helpers for Indonesian Rupiah amounts."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


_EXPLICIT_CURRENCY = re.compile(
    r"\b(?:Rp\.?|IDR)\s*(?P<amount>[+-]?\d+(?:[.,]\d+)*)",
    re.IGNORECASE,
)
_IMPLICIT_CURRENCY = re.compile(
    r"(?P<label>\b(?:harga(?:\s+(?:jual|awal|asli|akhir))?|hpp|"
    r"biaya(?:\s+produksi)?|pendapatan|omzet|revenue|"
    r"diskon(?:\s+nominal)?)\b\s*(?:(?:adalah|sebesar|:|=)\s*)?)"
    r"(?P<amount>[+-]?\d+(?:[.,]\d+)*)(?!\w|[.,]\d|\s*%)",
    re.IGNORECASE,
)


def _as_decimal(value: int | float | Decimal | str) -> Decimal:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError("Nilai mata uang harus berupa angka yang valid.") from error
    if not amount.is_finite():
        raise ValueError("Nilai mata uang harus berupa angka yang terbatas.")
    return amount


def format_currency_idr(value: int | float | Decimal | str) -> str:
    """Format a numeric amount as whole Rupiah using Indonesian grouping."""
    amount = _as_decimal(value).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    integer_amount = int(amount)
    sign = "-" if integer_amount < 0 else ""
    grouped = f"{abs(integer_amount):,}".replace(",", ".")
    return f"{sign}Rp{grouped}"


def _parse_amount_token(value: str) -> Decimal:
    normalized = value.replace(" ", "")
    if "." in normalized and "," in normalized:
        decimal_separator = (
            "," if normalized.rfind(",") > normalized.rfind(".") else "."
        )
        grouping_separator = "," if decimal_separator == "." else "."
        normalized = normalized.replace(grouping_separator, "")
        normalized = normalized.replace(decimal_separator, ".")
    elif "." in normalized or "," in normalized:
        separator = "." if "." in normalized else ","
        groups = normalized.split(separator)
        if len(groups) > 2 or (len(groups) == 2 and len(groups[1]) == 3):
            normalized = "".join(groups)
        else:
            normalized = normalized.replace(separator, ".")
    return _as_decimal(normalized)


def format_currency_in_text(text: str) -> str:
    """Normalize explicit Rupiah tokens and amounts directly labeled as money."""
    def format_match(match: re.Match[str]) -> str:
        # Rounding the mantissa would change Rp1,5 juta into Rp2 juta.
        if re.match(r"\s*(?:ribu|juta|miliar|thousand|million|billion)\b",
                    match.string[match.end():], re.I):
            return match[0]
        label = match.groupdict().get("label", "")
        return label + format_currency_idr(_parse_amount_token(match["amount"]))

    explicit = _EXPLICIT_CURRENCY.sub(
        format_match,
        text,
    )
    return _IMPLICIT_CURRENCY.sub(
        format_match,
        explicit,
    )
