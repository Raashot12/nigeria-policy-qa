# Policy & Budget Q&A Assistant

Ask questions about Nigerian policy documents and budgets, and get answers **with sources**.
It's a learn-by-building machine learning project built in four stages: text processing,
then pandas budget analysis, then semantic search with retrieval-augmented generation (RAG),
then a deployed web app.

## Quickstart

```powershell
uv sync
uv run policy-qa --help
```

## Checks (the same ones CI runs)

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run lint-imports
```

## Documentation

- [Architecture design](docs/design/2026-12-01-architecture-design.md)
- [Plan: foundation + Stage 1](docs/plans/2026-12-01-foundation-and-stage-1.md)
- [Decision records](docs/decisions/)
- [Data sources](data/README.md)
