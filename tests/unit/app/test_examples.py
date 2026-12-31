"""The example questions, whose saved answers are shown without calling Claude."""

import json
from pathlib import Path

import pytest

from policy_qa import pipeline
from policy_qa.app.examples import load_examples
from policy_qa.config import Settings
from policy_qa.core.exceptions import DataValidationError
from policy_qa.generation.answer import cited_numbers
from tests.fakes import FakeEmbedder

DATA = Path(__file__).resolve().parents[3] / "data"
EXAMPLES = DATA / "app" / "examples.json"


@pytest.fixture
def index(monkeypatch: pytest.MonkeyPatch) -> pipeline.LoadedIndex:
    monkeypatch.setattr(pipeline, "make_embedder", lambda settings: FakeEmbedder(dim=384))
    return pipeline.load_index(Settings(data_dir=DATA, _env_file=None))


def test_committed_examples_load(index: pipeline.LoadedIndex) -> None:
    examples = load_examples(EXAMPLES, index)
    assert [example.label for example in examples] == [
        "Defence in 2026",
        "2026 oil price",
        "2026 deficit",
        "2026 inflation",
        "Goals of the 2026 budget",
        "2025 budget deadline",
    ]
    passages = {chunk.text for chunk in index.chunks}
    for example in examples:
        answer = example.answer
        assert answer.status == "answered"
        assert {c.number for c in answer.citations} == set(cited_numbers(answer.text))
        assert all(citation.quote in passages for citation in answer.citations)


def test_example_with_a_missing_passage_is_refused(
    index: pipeline.LoadedIndex, tmp_path: Path
) -> None:
    rows = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    rows[0]["citations"][0]["chunk_id"] = "gone"
    path = tmp_path / "examples.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(DataValidationError, match=r"examples\.json.*build_examples"):
        load_examples(path, index)


@pytest.mark.parametrize("content", ["not json", '[{"label": "x"}]', None])
def test_damaged_or_missing_file_is_refused(
    index: pipeline.LoadedIndex, tmp_path: Path, content: str | None
) -> None:
    path = tmp_path / "examples.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(DataValidationError, match=r"examples\.json"):
        load_examples(path, index)
