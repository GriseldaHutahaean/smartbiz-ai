from decimal import Decimal

import pytest

from currency import format_currency_idr, format_currency_in_text


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (25000, "Rp25.000"),
        (Decimal("1500000"), "Rp1.500.000"),
        (Decimal("22500.4"), "Rp22.500"),
        (Decimal("22500.5"), "Rp22.501"),
        (-12500, "-Rp12.500"),
    ],
)
def test_format_currency_idr_uses_rupiah_grouping(amount, expected):
    assert format_currency_idr(amount) == expected


def test_currency_presentation_normalizes_money_without_formatting_stock_or_percent():
    assert format_currency_in_text(
        "Harga jual 25000, pendapatan Rp 1,500,000, stok 14 unit, diskon 10%."
    ) == (
        "Harga jual Rp25.000, pendapatan Rp1.500.000, "
        "stok 14 unit, diskon 10%."
    )


def test_currency_formatter_rejects_non_finite_values():
    with pytest.raises(ValueError, match="terbatas"):
        format_currency_idr(float("inf"))


def test_display_preserves_fractional_millions():
    assert format_currency_in_text("Omzet Rp1,5 juta.") == "Omzet Rp1,5 juta."
