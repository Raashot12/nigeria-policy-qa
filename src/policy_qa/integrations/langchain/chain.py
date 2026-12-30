"""The LangChain version of ``ask``: LangChain finds the passages and calls Claude, we check.

The chain is written in LangChain's own style (LCEL), where ``|`` passes each step's result to the
next: prompt | chat model | stop-reason check | text. The prompt, the model settings, the "not
found" threshold and the answer check are the same as our own version's, so a difference in the
results comes from LangChain's reading, splitting and searching.
"""

from typing import Any

import anthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore

from policy_qa.config import Settings
from policy_qa.core.models import Answer, SearchHit
from policy_qa.generation.answer import check_answer
from policy_qa.generation.llm import (
    ANSWER_MAX_TOKENS,
    FALLBACK_BETA,
    FALLBACK_MODELS,
    check_stop_reason,
    translate_api_error,
)
from policy_qa.generation.prompts import NOT_FOUND, RULES, format_sources
from policy_qa.ingest.corpus import load_sources
from policy_qa.integrations.langchain import index
from policy_qa.integrations.langchain.retriever import LangChainRetriever, to_chunk

TEMPLATE = "{rules}\n\nSources:\n\n{sources}\n\nQuestion: {question}"


def build_chain(chat_model: BaseChatModel) -> Runnable[dict[str, str], str]:
    """The answer chain. It takes ``question`` and ``sources`` and gives the model's text."""
    prompt = ChatPromptTemplate.from_messages([("human", TEMPLATE)]).partial(rules=RULES)
    return prompt | chat_model | RunnableLambda(_finished) | StrOutputParser()


def make_chat_model(settings: Settings) -> BaseChatModel:
    """Claude through LangChain, with the same request settings as our ``ClaudeClient``."""
    from langchain_anthropic import ChatAnthropic

    options: dict[str, Any] = {
        "model": settings.llm_model,
        "max_tokens": ANSWER_MAX_TOKENS,
        "output_config": {"effort": settings.llm_effort},
    }
    if settings.llm_model in FALLBACK_MODELS:
        options |= {"betas": [FALLBACK_BETA], "model_kwargs": {"fallbacks": "default"}}
    return ChatAnthropic(**options)


def ask_langchain(
    question: str, settings: Settings, *, chat_model: BaseChatModel | None = None
) -> Answer:
    """Answer ``question`` as ``pipeline.ask`` does, with LangChain's index, search and chain.

    ``chat_model`` lets tests pass a stand-in. Raises the same errors as ``pipeline.ask``.
    """
    store = index.load_langchain_index(settings, index.make_embeddings(settings))
    best = best_passage(store, question)
    if not best or best[0].score < settings.answer_min_similarity:
        return Answer(question, NOT_FOUND, (), tuple(best), "not_found")
    hits = LangChainRetriever(store).search(question, k=settings.answer_passages)

    entries = load_sources(settings.corpus_dir / "sources.csv")
    titles = {entry.doc_id: entry.title for entry in entries}
    sources = format_sources(hits, titles, {entry.doc_id: entry.format for entry in entries})
    try:
        chain = build_chain(chat_model or make_chat_model(settings))
        reply = chain.invoke({"question": question, "sources": sources})
    except (anthropic.AnthropicError, TypeError) as error:
        raise translate_api_error(error, settings.llm_model) from None
    return check_answer(question, reply, hits, titles=titles)


def best_passage(store: InMemoryVectorStore, question: str) -> list[SearchHit]:
    """The passage most similar to ``question`` (or none): the "not found" threshold uses it."""
    return [
        SearchHit(to_chunk(doc), score, f"langchain similarity {score:.2f}")
        for doc, score in store.similarity_search_with_score(question, k=1)
    ]


def _finished(message: BaseMessage) -> BaseMessage:
    check_stop_reason(message.response_metadata.get("stop_reason"))
    return message
