"""The page's charts, drawn live in the visitor's browser.

Each function returns an Altair chart: a description of the bars plus their figures. Unlike the
matplotlib pictures in ``analysis.plots`` (used by the notebook), these charts show each figure on
hover or tap, fit the screen, and take their colours from the page's light or dark theme, so no
colour is set here. Amounts are in billions of naira, and every amount axis starts at zero.
"""

import altair as alt
import pandas as pd

from policy_qa.analysis.budget import BILLION

BAR = 22  # pixels


def top_ministries(rows: pd.DataFrame, column: str, amount: str) -> alt.LayerChart:
    """Horizontal bars, one per row, in the order given. ``amount`` says what the figures are."""
    data = pd.DataFrame({"Ministry": rows["ministry"], "Amount": rows[column] / BILLION})
    bars = (
        alt.Chart(data)
        .mark_bar(size=BAR, cornerRadiusEnd=4)
        .encode(
            x=alt.X("Amount:Q", title=amount, scale=alt.Scale(zero=True), axis=_axis()),
            y=alt.Y("Ministry:N", title=None, sort=data["Ministry"].tolist()),
            tooltip=["Ministry:N", _figure(amount)],
        )
    )
    return alt.LayerChart(layer=[bars], height=alt.Step(36))


def ministry_by_year(rows: pd.DataFrame, column: str, amount: str) -> alt.LayerChart:
    """One bar per year. No figures are written on the bars: chart text ignores the dark theme."""
    data = pd.DataFrame({"Year": rows["year"].astype(str), "Amount": rows[column] / BILLION})
    bars = (
        alt.Chart(data)
        .mark_bar(size=BAR * 2, cornerRadiusEnd=4)
        .encode(
            x=alt.X("Year:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Amount:Q", title=amount, scale=alt.Scale(zero=True), axis=_axis()),
            tooltip=["Year:N", _figure(amount)],
        )
    )
    return alt.LayerChart(layer=[bars], height=300)


def _axis() -> alt.Axis:
    return alt.Axis(format=",.0f", tickCount=5)


def _figure(amount: str) -> alt.Tooltip:
    return alt.Tooltip("Amount:Q", title=amount, format=",.1f")
