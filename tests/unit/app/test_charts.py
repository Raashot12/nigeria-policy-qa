"""The page's charts are live drawings: the browser gets the figures, not a picture of them."""

import pandas as pd
import pytest

pytest.importorskip("altair")

from policy_qa.app.charts import ministry_by_year, top_ministries

TOP = pd.DataFrame({"ministry": ["Defence", "Education"], "total": [3_000e9, 1_500.25e9]})
TREND = pd.DataFrame({"year": [2024, 2026], "total": [1_000e9, 1_500.25e9]})


def rows(spec: dict) -> list[dict]:  # type: ignore[type-arg]
    (data,) = spec["datasets"].values()
    return data


def test_top_ministries_keeps_the_order_and_figures() -> None:
    spec = top_ministries(TOP, "total", "Billion naira").to_dict()
    assert [(r["Ministry"], r["Amount"]) for r in rows(spec)] == [
        ("Defence", 3000.0),
        ("Education", 1500.25),
    ]
    text = str(spec)
    assert "Billion naira" in text
    assert "'sort': ['Defence', 'Education']" in text  # the largest at the top, not A to Z


def test_ministry_by_year_shows_only_the_years_it_has() -> None:
    spec = ministry_by_year(TREND, "total", "Billion naira, 2024 prices").to_dict()
    assert [(r["Year"], r["Amount"]) for r in rows(spec)] == [("2024", 1000.0), ("2026", 1500.25)]
    assert "Billion naira, 2024 prices" in str(spec)


@pytest.mark.parametrize(
    ("spec", "amount_axis"),
    [
        (top_ministries(TOP, "total", "Billion naira").to_dict(), "x"),
        (ministry_by_year(TREND, "total", "Billion naira").to_dict(), "y"),
    ],
)
def test_bars_start_at_zero_and_show_their_figures(
    spec: dict,  # type: ignore[type-arg]
    amount_axis: str,
) -> None:
    for layer in spec["layer"]:
        assert layer["mark"]["type"] == "bar"  # text in a chart stays black in the dark theme
        assert layer["encoding"][amount_axis]["scale"]["zero"] is True
        assert [tip["format"] for tip in layer["encoding"]["tooltip"] if "format" in tip] == [
            ",.1f"
        ]
