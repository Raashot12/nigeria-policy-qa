"""The search index in data/index/ is committed, because the web app has no documents to build it
from. These tests fail if it is missing from git or no longer matches the library."""

import subprocess
from pathlib import Path

import pytest

from policy_qa import pipeline
from policy_qa.config import Settings
from tests.fakes import FakeEmbedder

ROOT = Path(__file__).resolve().parents[2]
INDEX_FILES = {"chunks.jsonl", "ids.json", "manifest.json", "vectors.npy"}


def test_index_files_are_tracked_by_git() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "data/index"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert set(listed) == {f"data/index/{name}" for name in INDEX_FILES}


def test_committed_index_matches_the_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """If this fails after changing sources.csv or a chunk setting: run `policy-qa index` and
    commit data/index/."""
    # Remove any POLICY_QA_* settings of the developer's own: the app uses the defaults.
    for name in Settings.model_fields:
        monkeypatch.delenv(f"POLICY_QA_{name.upper()}", raising=False)
    monkeypatch.setattr(pipeline, "make_embedder", lambda settings: FakeEmbedder(dim=384))
    index = pipeline.load_index(Settings(data_dir=ROOT / "data", _env_file=None))
    assert {chunk.doc_id for chunk in index.chunks} == set(index.titles)
    assert index.semantic.store.ids == tuple(chunk.chunk_id for chunk in index.chunks)
