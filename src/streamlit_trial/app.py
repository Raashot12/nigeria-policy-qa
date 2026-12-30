"""THROWAWAY trial: does our search fit in Streamlit Community Cloud's memory?

It loads the real search index and model, searches, draws one chart and shows the memory used.
It never calls Claude and needs no key. The real Stage 4 app will be written separately, and
this folder will then be deleted.
"""

import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import psutil  # type: ignore[import-untyped]  # noqa: E402
import streamlit as st  # type: ignore[import-not-found]  # noqa: E402

from policy_qa import pipeline  # noqa: E402
from policy_qa.analysis.plots import top_n_bar  # noqa: E402
from policy_qa.config import Settings  # noqa: E402
from policy_qa.core.exceptions import PolicyQAError  # noqa: E402

SETTINGS = Settings(data_dir=ROOT / "data", _env_file=None)  # type: ignore[call-arg]

# The index isn't on the main branch, so fetch it from one fixed commit of the trial branch.
INDEX_URL = (
    "https://raw.githubusercontent.com/Raashot12/nigeria-policy-qa/"
    "78ad887bdf201f7fa6ab710a7620c4d69c83d925/data/index/"
)
INDEX_FILES = ("chunks.jsonl", "ids.json", "vectors.npy", "manifest.json")


def fetch_index(folder: Path) -> None:
    """Download the index files that are missing; files already there are left alone."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in INDEX_FILES:
        if not (folder / name).exists():
            with urllib.request.urlopen(INDEX_URL + name, timeout=60) as response:
                content = response.read()
            (folder / name).write_bytes(content)


@st.cache_resource(show_spinner="Loading the search model (the first visit is slow)...")
def load():  # type: ignore[no-untyped-def]
    """One shared copy of the index and model for every visitor."""
    start = time.perf_counter()
    fetch_index(SETTINGS.data_dir / "index")
    search = pipeline.retriever_for(pipeline.load_index(SETTINGS), "hybrid")
    search.search("warm up", k=1)
    return search, pipeline.document_labels(SETTINGS), time.perf_counter() - start


st.set_page_config(page_title="Budget search: hosting trial")
st.title("Budget search: hosting trial")
st.caption("A temporary test page. It searches official documents and doesn't write answers.")

search, (titles, formats), seconds = load()
question = st.text_input("Search the budget documents", "How much is allocated to defence in 2026?")
try:
    start = time.perf_counter()
    hits = search.search(question, k=5)
    st.write(f"Searched in {(time.perf_counter() - start) * 1000:.0f} ms")
    for hit in hits:
        c = hit.chunk
        where = "web page" if formats[c.doc_id] == "html" else f"page {c.page}"
        st.markdown(f"**{titles[c.doc_id]}, {where}**")
        st.text(c.text)
except PolicyQAError as error:
    st.error(str(error))

budget, _ = pipeline.load_budget_data(SETTINGS.data_dir)
figure = top_n_bar(budget, 2026)
st.pyplot(figure, clear_figure=True)

memory = psutil.Process().memory_info().rss / 2**20
left, right = st.columns(2)
left.metric("Memory used", f"{memory:.0f} MB")
right.metric("Model and index loaded in", f"{seconds:.1f} s")
