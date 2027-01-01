"""The public web page. Run it with: uv run streamlit run src/policy_qa/app/streamlit_app.py

This file only draws the page. The rules live in tested modules: ``pipeline`` (answers and their
checks), ``limits`` (how many questions), ``examples`` and ``text``.

Streamlit runs this whole file again at every click. So the index is loaded once and shared, and
a new question is asked only when Ask is pressed, never because the page was redrawn.
"""

import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))  # the host runs this file without installing the package

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from policy_qa import pipeline  # noqa: E402
from policy_qa.analysis.budget import BILLION, to_real_terms, top_n  # noqa: E402
from policy_qa.app import charts, limits  # noqa: E402
from policy_qa.app.examples import Example, load_examples  # noqa: E402
from policy_qa.app.text import source_line, to_markdown  # noqa: E402
from policy_qa.app.theme_button import theme_button  # noqa: E402
from policy_qa.config import Settings  # noqa: E402
from policy_qa.core.exceptions import LLMError, QueryError, UsageLimitError  # noqa: E402
from policy_qa.core.models import Answer, Citation  # noqa: E402
from policy_qa.ingest.corpus import load_sources  # noqa: E402

logger = logging.getLogger(__name__)

MAX_QUESTION = 300  # characters; Streamlit enforces it in the browser and on the server
REMEMBERED_ANSWERS = 200

NAME = "Ask the Nigerian Federal Budget"
FREE_PARTS = "The examples and charts still work."
NOT_FOUND = (
    "I couldn't find that in the documents. They cover the federal budget for 2024 to 2026, "
    "not state budgets or later years."
)
UNVERIFIED = "I couldn't write an answer that passed our checks. These are the closest passages:"
VISIT_USED = f"You've used your 3 new questions for this visit. {FREE_PARTS}"
DAY_USED = "Today's questions are used up. New ones open at midnight, Lagos time. " + FREE_PARTS
MONTH_USED = f"The monthly question limit has been reached. {FREE_PARTS}"
UNAVAILABLE = f"Answers aren't available right now. Please try again later. {FREE_PARTS}"
PRIVACY = (
    "Your question is sent to Anthropic's Claude to write the answer. "
    "Please don't include personal details."
)
NO_WORDS = "Please type a question in words."
ABOUT = """
This is a personal learning project, not an official government service. It answers from six
official documents about the 2024 to 2026 federal budgets. Every answer must cite its sources, and
any figure that isn't in a cited source is rejected.

In testing, it answered 30 of 33 questions correctly and refused all 8 that the documents can't
answer. Those are small tests, and some of the questions helped shape the search, so expect
mistakes and check the source.

Questions are sent to Anthropic's Claude.
[The code is on GitHub](https://github.com/Raashot12/nigeria-policy-qa).
"""
STYLE = """<style>
/* On a phone, Streamlit's "Press Enter to submit" hint covers the question being typed. */
[data-testid='InputInstructions'] {display: none}
/* The dark theme's green is too light behind white letters, so Ask keeps the darker green. */
[data-testid='stBaseButton-primaryFormSubmit'] {background: #00693e; border-color: #00693e}
</style>"""
BROKEN = "The page couldn't load. Please try again later."


@dataclass
class Shared:
    """What every visitor shares: loaded once, when the app starts."""

    engine: pipeline.AnswerEngine
    examples: tuple[Example, ...]
    urls: dict[str, str]
    day: limits.DailyLimit
    answers: dict[str, Answer] = field(default_factory=dict)  # new answers, by question


@st.cache_resource(show_spinner="Opening the budget documents. The first visit takes a minute...")
def load_shared() -> Shared:
    settings = Settings(data_dir=ROOT / "data", backend="handmade")
    engine = pipeline.load_engine(settings)
    engine.index.semantic.search("budget", k=1)  # loads the search model now, not at a question
    return Shared(
        engine=engine,
        examples=load_examples(settings.data_dir / "app" / "examples.json", engine.index),
        urls={s.doc_id: s.url for s in load_sources(settings.corpus_dir / pipeline.SOURCES_FILE)},
        day=limits.DailyLimit(limits.DAILY_QUESTIONS),
    )


def new_answer(question: str, shared: Shared, visit: limits.VisitLimit) -> Answer | str:
    """The answer to a typed question, or the words that say why there isn't one."""
    question = " ".join(question.split())
    key = question.casefold()
    if key in shared.answers:
        return shared.answers[key]
    llm = limits.CountedLLM(pipeline.make_llm(shared.engine.index.settings), shared.day, visit)
    try:
        answer = pipeline.ask_loaded(question, shared.engine, llm)
    except QueryError:
        return NO_WORDS
    except limits.LimitReachedError as error:
        return VISIT_USED if error.scope == "visit" else DAY_USED
    except UsageLimitError:
        return MONTH_USED
    except LLMError as error:
        logger.warning("No answer from Claude: %s", error)  # these messages hold no question or key
        return UNAVAILABLE
    except Exception as error:
        # Only the type: an unexpected error's own words could hold the question or the key.
        logger.error("Unexpected error while answering: %s", type(error).__name__)
        return UNAVAILABLE
    if len(shared.answers) >= REMEMBERED_ANSWERS:
        shared.answers.pop(next(iter(list(shared.answers))), None)
    shared.answers[key] = answer
    return answer


def show_result(result: Answer | str, shared: Shared) -> None:
    if isinstance(result, str):
        st.info(result)
        return
    st.subheader(to_markdown(result.question), anchor=False)
    if result.status == "not_found":
        st.info(NOT_FOUND)
    elif result.status == "unverified":
        st.info(UNVERIFIED)
        closest = [
            Citation(rank, hit.chunk.doc_id, hit.chunk.page, hit.chunk.text)
            for rank, hit in enumerate(result.hits[:3], start=1)
        ]
        show_sources(closest, shared)
    else:
        st.markdown(to_markdown(result.text))
        st.markdown("**Sources**")
        show_sources(sorted(result.citations, key=lambda c: c.number), shared)


def show_sources(citations: Sequence[Citation], shared: Shared) -> None:
    index = shared.engine.index
    for citation in citations:
        label, link, url = source_line(citation, index.titles, index.formats, shared.urls)
        with st.container(border=True):
            st.markdown(f"**{to_markdown(label)}**")
            st.text(" ".join(citation.quote.split()))
            st.markdown(f"[{link}]({url})")


def ask_page(shared: Shared) -> None:
    visit = st.session_state.setdefault("visit", limits.VisitLimit(limits.VISIT_QUESTIONS))

    st.markdown("Try an example:")
    with st.container(horizontal=True):
        for example in shared.examples:
            if st.button(example.label):
                st.session_state["result"] = example.answer

    with st.form("question", border=False):
        question = st.text_input(
            "Or ask your own question",
            max_chars=MAX_QUESTION,
            placeholder="How much oil will Nigeria produce per day in 2026?",
        )
        asked = st.form_submit_button("Ask", type="primary")
    if asked:
        with st.spinner("Reading the documents and checking the answer..."):
            result = new_answer(question, shared, visit)
        st.session_state["result"] = result
    st.caption(PRIVACY)
    st.caption(
        f"New questions left: {min(visit.left(), shared.day.left())} for this visit, "
        f"{shared.day.left()} today for all visitors."
    )

    if "result" in st.session_state:
        show_result(st.session_state["result"], shared)


@st.cache_data
def load_numbers() -> pd.DataFrame:
    """Each ministry's budget by year, with the inflation-adjusted columns added."""
    return to_real_terms(*pipeline.load_budget_data(ROOT / "data"))


def explore_page() -> None:
    numbers = load_numbers()
    st.markdown(
        "These charts cover 15 sector ministries, not the whole budget. The figures come from the "
        "Appropriation Acts, so they can differ from the totals in a speech."
    )
    real = st.toggle("Adjust for inflation (show 2024 prices)")
    if real:
        st.caption("The 2026 adjustment uses prices from January to November.")
    column = "total_real" if real else "total"
    amount = "Billion naira, 2024 prices" if real else "Billion naira"

    st.subheader("Largest ministry budgets", anchor=False)
    year = st.selectbox("Year", sorted(numbers["year"].unique(), reverse=True))
    top = top_n(numbers, year, column=column)
    st.altair_chart(
        charts.top_ministries(top, column, amount),
        alt=f"Bar chart of the 10 largest ministry budgets in {year}. Figures below.",
    )
    show_figures(top["ministry"], top[column], "Ministry", amount)

    st.subheader("One ministry over time", anchor=False)
    ministry = st.selectbox("Ministry", sorted(numbers["ministry"].unique()))
    trend = numbers[numbers["ministry"] == ministry].sort_values("year")
    st.altair_chart(
        charts.ministry_by_year(trend, column, amount),
        alt=f"Bar chart of the {ministry} budget by year. Figures below.",
    )
    show_figures(trend["year"].astype(str), trend[column], "Year", amount)


def show_figures(names: pd.Series, amounts: pd.Series, name: str, amount: str) -> None:
    """The chart's figures as a table, also for screen readers and for copying."""
    billions = (amounts / BILLION).map("{:,.1f}".format)
    st.table(pd.DataFrame({name: names, amount: billions}), hide_index=True)


def about_page() -> None:
    st.markdown(ABOUT)


def main() -> None:
    st.set_page_config(page_title=NAME)
    st.html(STYLE)
    with st.container(horizontal=True, horizontal_alignment="right"):
        theme_button(key="light_dark", width="content")
    st.title(NAME, anchor=False)
    st.markdown("Answers from official documents, 2024 to 2026, with sources you can check.")

    pages = {
        "Ask": lambda: ask_page(load_shared()),
        "Explore the numbers": explore_page,
        "About": about_page,
    }
    # Only the open tab is drawn, and each fails on its own: the charts work without the search.
    for tab, draw in zip(
        st.tabs(list(pages), on_change="rerun", key="tab"), pages.values(), strict=True
    ):
        if tab.open:
            with tab:
                try:
                    draw()
                except Exception as error:
                    logger.error("The page failed: %s", type(error).__name__)
                    st.warning(BROKEN)


main()
