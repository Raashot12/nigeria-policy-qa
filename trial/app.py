"""THROWAWAY trial: does our search fit in Streamlit Community Cloud's memory?

It loads the real search index and model, searches, draws one chart and shows the memory used.
It never calls Claude and needs no key. The real Stage 4 app will be written separately.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import psutil
import streamlit as st

from policy_qa import pipeline
from policy_qa.analysis.plots import top_n_bar
from policy_qa.config import Settings
from policy_qa.core.exceptions import PolicyQAError

SETTINGS = Settings(data_dir=ROOT / "data", _env_file=None)


@st.cache_resource(show_spinner="Loading the search model (the first visit is slow)...")
def load():
    """One shared copy of the index and model for every visitor."""
    start = time.perf_counter()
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
