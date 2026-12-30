# Evaluation data

- **`golden_qa.jsonl`**: 33 questions with the document and page(s) where each answer is, a short
  `evidence` quote from that page, the `split` (`dev` for improving, `test` kept back), and, since
  Stage 3 part 2, an `answer`: a short string a correct written answer must contain. When several
  wordings are fine, they are separated by `|`; parts that must all be present are joined by `&`
  (for example `macroeconomic stability&investment environment&human capital`). Numbers and words
  match whole (`1.84` does not match `11.84`).
  Some questions also accept another place (`also`), when a second document states the same answer.
- **`not_found.jsonl`**: 8 questions the library **cannot** answer (wrong years such as a 2027 police
  budget, or topics outside the documents such as a state budget). The right reply is
  "Not found in the provided documents."

**Who wrote them:** Claude, at the owner's request.
- The questions were written on 2026-12-29 from the documents' text, before any search was run.
- The expected answers and the unanswerable questions were added on 2026-12-30, again from the
  documents' text. A script checked that each unanswerable question's topic isn't covered by any
  page.
- Tests check that every evidence quote and every expected answer is on its page.
