"""The public web page. Run it with: uv run streamlit run src/policy_qa/app/streamlit_app.py

This file only draws the page. The rules live in tested modules: ``pipeline`` (answers and their
checks), ``limits`` (how many questions), ``examples`` and ``text``.

The layout is a chat: pages and this visit's chats in the sidebar, questions and answers in the
middle, and the question box below. Each question is still answered on its own: earlier questions
aren't sent with it.

Streamlit runs this whole file again at every click. So the index is loaded once and shared, and
every answer is kept with its question: redrawing the page never asks again.
"""

import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import shorten
from typing import TypedDict
from uuid import uuid4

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
CHAT_NAME = 40  # characters of a chat's first question shown in the sidebar
IMAGES = Path(__file__).parent / "images"
STYLE = """<style>
/* A question is a rounded bubble on the right. The grey suits both the light and dark theme. */
[class*='st-key-question-'] {
  background: rgba(128, 128, 128, 0.16); border-radius: 1.25rem; padding: 0.6rem 1.1rem;
  max-width: 34rem; margin-left: auto; overflow-wrap: anywhere;
  scroll-margin-top: 4.5rem; /* stays clear of the bar at the top when the page moves to it */
}
</style>"""
BROKEN = "The page couldn't load. Please try again later."


class Turn(TypedDict):
    """One question in a chat. The result is None until it's answered."""

    question: str
    result: Answer | str | None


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


def open_chat(chat_id: str | None = None) -> None:
    """Show an earlier chat, or a new empty one."""
    st.session_state["chat"] = chat_id or uuid4().hex
    st.session_state["page"] = "Ask"


def this_chat() -> list[Turn]:
    """The questions and answers on screen."""
    if "chat" not in st.session_state:
        st.session_state["chat"] = uuid4().hex
    chats: dict[str, list[Turn]] = st.session_state.setdefault("chats", {})
    return chats.setdefault(st.session_state["chat"], [])


def add_typed_question() -> None:
    question = " ".join((st.session_state["typed"] or "")[:MAX_QUESTION].split())
    if question:
        this_chat().append({"question": question, "result": None})


def add_example(answer: Answer) -> None:
    this_chat().append({"question": answer.question, "result": answer})


def question_box() -> None:
    st.chat_input(
        "Ask about the 2024 to 2026 federal budgets",
        key="typed",
        max_chars=MAX_QUESTION,
        submit_mode="disable",
        on_submit=add_typed_question,
    )


def show_examples(shared: Shared, chat: str) -> None:
    st.markdown("Try an example:", text_alignment="center")
    with st.container(horizontal=True, horizontal_alignment="center"):
        for example in shared.examples:
            st.button(
                example.label,
                key=f"example-{chat}-{example.label}",
                on_click=add_example,
                args=(example.answer,),
            )


def small_print(shared: Shared, visit: limits.VisitLimit) -> None:
    st.caption(
        f"{PRIVACY} New questions left: {min(visit.left(), shared.day.left())} for this visit, "
        f"{shared.day.left()} today for all visitors.",
        text_alignment="center",
    )


def ask_page() -> None:
    visit = st.session_state.setdefault("visit", limits.VisitLimit(limits.VISIT_QUESTIONS))
    turns = this_chat()
    chat = st.session_state["chat"]

    if not turns:  # the welcome, with the question box in the middle of the page
        st.space("large")
        st.title(NAME, anchor=False, text_alignment="center")
        st.markdown(
            "Answers from official documents, 2024 to 2026, with sources you can check.",
            text_alignment="center",
        )
        shared = load_shared()
        with st.container():
            question_box()
        show_examples(shared, chat)
        small_print(shared, visit)
        return

    with st.bottom:  # drawn before the answer, so it stays in place during the wait
        question_box()
        below = st.empty()
    shared = load_shared()
    with below.container():
        small_print(shared, visit)
    for number, turn in enumerate(turns):
        with (
            st.container(horizontal=True, horizontal_alignment="right"),
            st.container(key=f"question-{chat}-{number}", width="content"),
        ):
            st.markdown(to_markdown(turn["question"]), width="content")
        result = turn["result"]
        if result is None:
            with st.spinner("Reading the documents and checking the answer..."):
                result = turn["result"] = new_answer(turn["question"], shared, visit)
            with below.container():
                small_print(shared, visit)
        show_result(result, shared)
    if isinstance(turns[-1]["result"], str):  # no answer, but the examples still work
        show_examples(shared, chat)


@st.cache_data
def load_numbers() -> pd.DataFrame:
    """Each ministry's budget by year, with the inflation-adjusted columns added."""
    return to_real_terms(*pipeline.load_budget_data(ROOT / "data"))


def explore_page() -> None:
    st.title("Explore the numbers", anchor=False)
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
    st.title("About", anchor=False)
    st.markdown(ABOUT)


PAGES = {"Ask": ask_page, "Explore the numbers": explore_page, "About": about_page}


def open_page(name: str) -> None:
    st.session_state["page"] = name


def sidebar(page: str) -> None:
    with st.container(gap=None):
        st.button("New chat", icon=":material/edit_square:", type="tertiary", on_click=open_chat)
        for name, icon in (("Explore the numbers", "bar_chart"), ("About", "info")):
            st.button(
                f"**{name}**" if name == page else name,
                key=f"page-{name}",
                icon=f":material/{icon}:",
                type="tertiary",
                on_click=open_page,
                args=(name,),
            )
    asked = {chat: turns for chat, turns in st.session_state.get("chats", {}).items() if turns}
    if asked:
        st.caption("Chats from this visit")
        with st.container(gap=None):
            for chat, turns in reversed(asked.items()):
                name = to_markdown(shorten(turns[0]["question"], CHAT_NAME, placeholder="…"))
                is_open = page == "Ask" and chat == st.session_state.get("chat")
                st.button(
                    f"**{name}**" if is_open else name,
                    key=f"chat-{chat}",
                    type="tertiary",
                    wrap=False,
                    on_click=open_chat,
                    args=(chat,),
                )


def newest_question(page: str) -> str | None:
    """The key of the last question on screen, which the page moves to."""
    turns = this_chat() if page == "Ask" else []
    return f"question-{st.session_state['chat']}-{len(turns) - 1}" if turns else None


def main() -> None:
    st.set_page_config(page_title=NAME, page_icon=IMAGES / "logo.svg")
    dark = st.context.theme.type == "dark"
    st.logo(IMAGES / ("logo-white.svg" if dark else "logo.svg"), size="large")
    st.html(STYLE)
    page = st.session_state.setdefault("page", "Ask")
    with st.sidebar:
        sidebar(page)
    with st.container(horizontal=True, horizontal_alignment="right"):
        theme_button(
            key="light_dark",
            data={"question": newest_question(page)},
            width="content",
            on_switched_change=lambda: None,
        )
    try:
        PAGES[page]()
    except Exception as error:  # each page fails on its own: the charts work without the search
        logger.error("The page failed: %s", type(error).__name__)
        st.warning(BROKEN)


main()
