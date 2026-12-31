"""Make data/app/examples.json, the web app's example answers, without calling Claude.

Run: uv run python scripts/build_examples.py

Each answer was paid for in an earlier evaluation and saved in data/eval/runs/, but without its
passages. This repeats the search to get them back, runs the usual checks on the answer, and stops
if anything differs from what was saved.
"""

import json
import sys

from policy_qa.config import get_settings
from policy_qa.core.exceptions import PolicyQAError
from policy_qa.generation.answer import check_answer
from policy_qa.pipeline import load_engine

RUNS = ("2026-12-30-123028-dev.jsonl", "2026-12-30-125513-test.jsonl")
# The owner's choice of examples: the button's words, and the question's id in the golden set.
EXAMPLES = (
    ("Defence in 2026", "q09"),
    ("2026 oil price", "q12"),
    ("2026 deficit", "q11"),
    ("2026 inflation", "q18"),
    ("Goals of the 2026 budget", "q08"),
    ("2025 budget deadline", "q27"),
)


def main() -> int:
    settings = get_settings()
    engine = load_engine(settings)
    saved = {}
    for name in RUNS:
        lines = (settings.data_dir / "eval" / "runs" / name).read_text(encoding="utf-8")
        saved.update({row["question_id"]: row for row in map(json.loads, lines.splitlines())})

    rows = []
    for label, question_id in EXAMPLES:
        row = saved[question_id]
        hits = engine.search.search(row["question"], k=row["settings"]["answer_passages"])
        answer = check_answer(row["question"], row["text"], hits, titles=engine.index.titles)
        cited = [{"number": c.number, "doc_id": c.doc_id, "page": c.page} for c in answer.citations]
        if answer.status != "answered" or row["result"] != "correct" or cited != row["citations"]:
            print(f"Error: {question_id} no longer matches its saved answer", file=sys.stderr)
            return 1
        rows.append(
            {
                "label": label,
                "question_id": question_id,
                "question": answer.question,
                "text": answer.text,
                "citations": [
                    {"number": c.number, "chunk_id": hits[c.number - 1].chunk.chunk_id}
                    for c in answer.citations
                ],
            }
        )

    path = settings.data_dir / "app" / "examples.json"
    path.parent.mkdir(exist_ok=True)
    content = json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {len(rows)} examples to {path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PolicyQAError as error:
        sys.exit(f"Error: {error}")
