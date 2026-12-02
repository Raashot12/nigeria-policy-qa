# ADR-001: One package with swappable parts

**Date:** 2026-12-01 · **Status:** Accepted

## Context
The project grows through four stages: keyword search, then pandas, then semantic search/RAG,
then a web app. We needed a code structure that survives all four without rewrites, keeps every
piece testable on its own, and reads as professional work in a portfolio.

## Options considered
- **One package with swappable parts:** a single `policy_qa` package, where each stage adds
  new implementations behind stable interfaces.
- **A folder per stage:** the simplest start, but code is copied forward and Stage 4 has to
  stitch four codebases together.
- **Notebooks first, package later:** a fast start, but hard to test, and the later refactor
  is painful.

## Decision
One package (`src/policy_qa`) in layers: `core`, then the components, then `pipeline`, then
`cli`/`app`. Components meet through `typing.Protocol` interfaces (`Loader`, `Retriever`, …).
That means, for example, the Stage 3 `SemanticRetriever` can replace the Stage 1
`KeywordRetriever` without changes anywhere else. `import-linter` enforces the layer rule in CI.

## Consequences
- Good: each module can be tested in isolation, stages add to each other, and the git history
  tells the growth story (tagged `stage-1` … `stage-4`).
- Cost: interfaces and shared data types appear in week 1, earlier than a beginner would
  usually meet them.
