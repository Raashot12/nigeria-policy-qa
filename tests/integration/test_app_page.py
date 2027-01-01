"""The web page, run in memory by Streamlit's own AppTest: no browser, no network, no Claude."""

import tomllib
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

import streamlit as st
from streamlit.testing.v1 import AppTest

from policy_qa import pipeline
from policy_qa.app import limits
from policy_qa.config import Settings
from policy_qa.core.exceptions import LLMError, UsageLimitError
from tests.fakes import FakeEmbedder, FakeLLM

PAGE = Path(__file__).resolve().parents[2] / "src" / "policy_qa" / "app" / "streamlit_app.py"
QUESTION = "crude oil production in 2026"
UseLLM = Callable[..., FakeLLM]


@pytest.fixture(scope="module")
def engine() -> pipeline.AnswerEngine:
    """The real committed index with fake search vectors, loaded once for every test here."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "make_embedder", lambda settings: FakeEmbedder(dim=384))
        return pipeline.load_engine(Settings(data_dir=PAGE.parents[3] / "data"))


@pytest.fixture
def use_llm(engine: pipeline.AnswerEngine, monkeypatch: pytest.MonkeyPatch) -> Iterator[UseLLM]:
    """A page that uses the shared engine, with the page's own settings, and a fake model."""

    def load_engine(settings: Settings) -> pipeline.AnswerEngine:
        return replace(engine, index=replace(engine.index, settings=settings))

    monkeypatch.setattr(pipeline, "load_engine", load_engine)
    # Fake vectors aren't on the real scale, so the "not found" threshold is off unless a test
    # sets it.
    monkeypatch.setenv("POLICY_QA_ANSWER_MIN_SIMILARITY", "0")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    st.cache_resource.clear()

    def install(reply: str = "The answer [1].", error: Exception | None = None) -> FakeLLM:
        llm = FakeLLM(reply, error=error)  # type: ignore[arg-type]
        monkeypatch.setattr(pipeline, "make_llm", lambda settings: llm)
        return llm

    yield install
    st.cache_resource.clear()


def open_page() -> AppTest:
    page = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not page.exception
    return page


def ask(page: AppTest, question: str) -> AppTest:
    page.chat_input[0].set_value(question)
    page.run()
    assert not page.exception
    return page


def words(page: AppTest) -> str:
    """Every word on the page."""
    kinds = ("title", "header", "subheader", "markdown", "caption", "text", "info", "warning")
    return "\n".join(str(item.value) for kind in kinds for item in page.get(kind))


def click(page: AppTest, label: str) -> AppTest:
    next(button for button in page.button if button.label == label).click()
    page.run()
    assert not page.exception
    return page


def test_first_view(use_llm: UseLLM) -> None:
    llm = use_llm()
    page = open_page()
    assert page.title[0].value == "Ask the Nigerian Federal Budget"
    assert "Your question is sent to Anthropic's Claude" in words(page)
    assert "3 for this visit" in words(page)
    assert llm.prompts == []


def test_example_shows_a_cited_answer_without_a_call(use_llm: UseLLM) -> None:
    llm = use_llm()
    page = click(open_page(), "2026 oil price")
    assert r"US\$64.90 per barrel" in words(page)
    assert "[10] 2026 Budget Speech, web page" in words(page).replace("\\", "")
    assert "Download the PDF, then go to page 32" in words(page)
    assert "3 for this visit" in words(page)
    assert llm.prompts == []


def test_sources_show_the_whole_passage(use_llm: UseLLM, engine: pipeline.AnswerEngine) -> None:
    """A shortened passage could leave out the very figure the answer cites."""
    use_llm()
    page = click(open_page(), "2025 budget deadline")
    (passage,) = (c.text for c in engine.index.chunks if c.chunk_id.endswith("2025:p27:c1"))
    assert [text.value for text in page.text] == [" ".join(passage.split())]


def test_new_question_shows_answer_and_only_cited_sources(use_llm: UseLLM) -> None:
    llm = use_llm("It is growing [2].")
    page = ask(open_page(), QUESTION)
    shown = words(page).replace("\\", "")
    assert "It is growing [2]." in shown
    assert "**[2] " in shown and "**[1] " not in shown
    assert "2 for this visit" in shown and "14 today" in shown
    assert len(llm.prompts) == 1


def test_a_chat_keeps_every_question_and_answer(use_llm: UseLLM) -> None:
    llm = use_llm("First reply [1].")
    page = ask(open_page(), QUESTION)
    assert not page.title  # the welcome gives way to the chat
    use_llm("Second reply [1].")
    ask(page, "crude oil in 2025")
    shown = words(page)
    places = [shown.index(t) for t in (QUESTION, "First reply", "oil in 2025", "Second reply")]
    assert places == sorted(places)
    assert len(llm.prompts) == 1  # the first question wasn't asked again


def test_the_page_moves_to_the_newest_question(use_llm: UseLLM) -> None:
    """Otherwise a second answer arrives below the screen, and the visitor sees only the first."""

    def target(page: AppTest) -> str:
        return str(page.get("bidi_component")[0].proto)

    use_llm()
    page = open_page()
    assert "question-" not in target(page)
    chat = page.session_state["chat"]
    assert f"question-{chat}-0" in target(ask(page, QUESTION))
    assert f"question-{chat}-1" in target(ask(page, "crude oil in 2025"))


def test_new_chat_and_back_to_an_earlier_one(use_llm: UseLLM) -> None:
    llm = use_llm()
    page = click(ask(open_page(), QUESTION), "New chat")
    assert page.title[0].value == "Ask the Nigerian Federal Budget"
    assert "The answer" not in words(page)
    assert "2 for this visit" in words(page)  # a new chat doesn't give new questions
    click(page, QUESTION)
    assert "The answer" in words(page)
    assert len(llm.prompts) == 1


def test_a_long_question_is_shortened_in_the_sidebar(use_llm: UseLLM) -> None:
    """Cut in the middle of a word or after a space, the bold marks would show as stars."""
    use_llm()
    page = click(open_page(), "2026 oil price")
    assert page.button[3].label == "**What crude oil price is the 2026 budget…**"


def test_each_visitor_sees_only_their_own_chats(use_llm: UseLLM) -> None:
    use_llm()
    ask(open_page(), QUESTION)
    assert not any(button.label == QUESTION for button in open_page().button)


def test_same_question_again_is_free(use_llm: UseLLM) -> None:
    llm = use_llm()
    page = ask(open_page(), QUESTION)
    ask(page, f"  {QUESTION.upper()}  ")
    assert len(llm.prompts) == 1
    ask(open_page(), QUESTION)  # another visitor
    assert len(llm.prompts) == 1


def test_redrawing_the_page_does_not_ask_again(use_llm: UseLLM) -> None:
    """Review Focus 2: Streamlit runs the whole page again at every click."""
    llm = use_llm()
    page = ask(open_page(), QUESTION)
    for _ in range(3):
        page.run()
    assert "The answer" in words(page)
    assert len(llm.prompts) == 1
    assert "2 for this visit" in words(page)


def test_not_found(use_llm: UseLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLICY_QA_ANSWER_MIN_SIMILARITY", "1")
    llm = use_llm()
    page = ask(open_page(), QUESTION)
    assert "I couldn't find that in the documents." in words(page)
    assert "3 for this visit" in words(page)
    assert llm.prompts == []


def test_unverified_hides_the_answer_and_shows_three_passages(use_llm: UseLLM) -> None:
    use_llm("It will be 987654 barrels, trust me [1].")
    page = ask(open_page(), QUESTION)
    assert "I couldn't write an answer that passed our checks." in words(page)
    assert "987654" not in words(page) and "trust me" not in words(page)
    assert len(page.text) == 3


@pytest.mark.parametrize("question", ["???", "..."])
def test_no_words(use_llm: UseLLM, question: str) -> None:
    llm = use_llm()
    page = ask(open_page(), question)
    assert "Please type a question in words." in words(page)
    assert llm.prompts == []


def test_a_blank_question_is_ignored(use_llm: UseLLM) -> None:
    use_llm()
    assert ask(open_page(), "   ").title


def test_question_is_never_longer_than_300_characters(use_llm: UseLLM) -> None:
    llm = use_llm()
    page = open_page()
    assert page.chat_input[0].proto.max_chars == 300
    ask(page, "budget " * 60)  # a visitor who gets round the browser's own check
    assert "budget " * 43 not in llm.prompts[0]
    assert "budget " * 43 not in words(page)


def test_visit_limit_message(use_llm: UseLLM) -> None:
    llm = use_llm()
    page = open_page()
    for year in (2024, 2025, 2026, 2027):
        ask(page, f"crude oil in {year}")
    assert "You've used your 3 new questions for this visit." in words(page)
    assert len(llm.prompts) == 3
    assert "5.41 trillion" in words(click(page, "Defence in 2026"))


def test_day_limit_message(use_llm: UseLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits, "DAILY_QUESTIONS", 1)
    llm = use_llm()
    ask(open_page(), QUESTION)
    page = ask(open_page(), "crude oil in 2025")
    assert "Today's questions are used up." in words(page)
    assert len(llm.prompts) == 1


def test_monthly_limit_message(use_llm: UseLLM) -> None:
    use_llm(error=UsageLimitError("the monthly limit has been reached"))
    page = ask(open_page(), QUESTION)
    assert "The monthly question limit has been reached." in words(page)


def test_claude_unavailable_message(use_llm: UseLLM) -> None:
    """Review Focus 4: visitors get plain words, never the advice meant for the owner."""
    use_llm(error=LLMError("not signed in to the Claude API: run `ant auth login`"))
    page = ask(open_page(), QUESTION)
    assert "Answers aren't available right now." in words(page)
    assert not any(term in words(page) for term in ("ant auth", "API", "signed in"))
    assert "5.41 trillion" in words(click(page, "Defence in 2026"))


def test_a_failure_is_not_remembered_as_an_answer(use_llm: UseLLM) -> None:
    use_llm(error=LLMError("offline"))
    page = ask(open_page(), QUESTION)
    use_llm("Back again [1].")
    assert "Back again" in words(ask(page, QUESTION))


def test_key_never_appears(
    use_llm: UseLLM, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    made_up = "made-up-value-for-this-test"
    use_llm(error=RuntimeError(f"unexpected: {made_up}"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", made_up)
    page = ask(open_page(), QUESTION)
    assert "Answers aren't available right now." in words(page)
    assert made_up not in words(page)
    assert made_up not in caplog.text
    assert QUESTION not in caplog.text  # nor are visitors' questions logged


def test_page_that_cannot_load(use_llm: UseLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    use_llm()

    def broken(settings: object) -> None:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(pipeline, "load_engine", broken)
    page = open_page()
    assert "The page couldn't load." in words(page)
    assert "secret detail" not in words(page)


# --- Explore the numbers, and About ---------------------------------------------------------------


def open_view(name: str) -> AppTest:
    page = AppTest.from_file(str(PAGE), default_timeout=60)
    page.session_state["page"] = name
    page.run()
    assert not page.exception
    return page


def chart_specs(page: AppTest) -> list[str]:
    """What the browser is told to draw, for each live chart on the page."""
    return [chart.proto.spec for chart in page.get("vega_lite_chart")]


def test_explore_draws_live_charts_and_open_tables(use_llm: UseLLM) -> None:
    use_llm()
    page = open_view("Explore the numbers")
    assert len(chart_specs(page)) == 2
    assert not page.get("imgs")  # no pictures of charts
    assert page.selectbox[0].value == 2026  # the newest year first
    assert "15 sector ministries, not the whole budget" in words(page)
    assert [len(table.value) for table in page.table] == [10, 3]
    assert not page.expander  # the tables aren't hidden


def test_inflation_switch_changes_both_charts(use_llm: UseLLM) -> None:
    use_llm()
    page = open_view("Explore the numbers")
    assert not any("2024 prices" in spec for spec in chart_specs(page))
    before = [table.value.iloc[0, -1] for table in page.table]
    page.toggle[0].set_value(True).run()
    assert ["2024 prices" in spec for spec in chart_specs(page)] == [True, True]
    assert "prices from January to November" in words(page)
    assert all("2024 prices" in table.value.columns[-1] for table in page.table)
    assert page.table[0].value.iloc[0, -1] != before[0]


def test_every_year_and_ministry_draws_without_an_error(use_llm: UseLLM) -> None:
    use_llm()
    page = open_view("Explore the numbers")
    years, ministries = page.selectbox
    assert list(years.options) == ["2026", "2025", "2024"]
    assert len(ministries.options) == 15
    for index in range(15):
        page.selectbox[0].select_index(index % 3)
        page.selectbox[1].select_index(index)
        page.run()
        assert not page.exception
        assert "couldn't load" not in words(page)


def test_charts_work_when_answers_cannot_load(
    use_llm: UseLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_llm()

    def broken(settings: object) -> None:
        raise RuntimeError("no index")

    monkeypatch.setattr(pipeline, "load_engine", broken)
    page = open_view("Explore the numbers")
    assert len(chart_specs(page)) == 2
    assert "couldn't load" not in words(page)


def test_about_shows_scores_and_limits(use_llm: UseLLM) -> None:
    use_llm()
    shown = " ".join(words(open_view("About")).split())
    for phrase in (
        "not an official government service",
        "30 of 33",
        "all 8",
        "expect mistakes",
        "Anthropic",
        "https://github.com/Raashot12/nigeria-policy-qa",
    ):
        assert phrase in shown


def test_light_and_dark_button_is_on_every_page(use_llm: UseLLM) -> None:
    use_llm()
    for view in ("Ask", "Explore the numbers", "About"):
        buttons = [item.proto.component_name for item in open_view(view).get("bidi_component")]
        assert len(buttons) == 1 and buttons[0].endswith("light_dark"), view


def test_both_themes_are_defined() -> None:
    """Streamlit offers visitors light and dark only when the settings define both."""
    config = tomllib.loads((PAGE.parents[3] / ".streamlit" / "config.toml").read_text("utf-8"))
    assert {"light", "dark"} <= set(config["theme"])


def test_sidebar_opens_each_page(use_llm: UseLLM) -> None:
    use_llm()
    page = click(open_page(), "Explore the numbers")
    assert len(chart_specs(page)) == 2
    assert "personal learning project" in words(click(page, "About"))
    assert "Try an example:" in words(click(page, "New chat"))


@pytest.mark.parametrize(("name", "colour"), [("logo", "#00693E"), ("logo-white", "#FFFFFF")])
def test_logo_is_a_vector_drawing(name: str, colour: str) -> None:
    drawing = (PAGE.parent / "images" / f"{name}.svg").read_text(encoding="utf-8")
    assert drawing.startswith("<svg") and colour in drawing
    assert "<image" not in drawing and "<script" not in drawing
