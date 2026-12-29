# Stage 3 part 1 learning note

## What each part does (one or two sentences each, in my own words)

- **The document library** (`data/corpus/`, `scripts/fetch_corpus.py`): six official documents (the
  budget speeches, the 2025 signing remarks, two MTEFs and the 2025 Call Circular). `sources.csv`
  records where each one came from and a checksum (a fingerprint), so I can prove the file on my
  computer is the one that was recorded.
- **PdfLoader** (`ingest/pdf_loader.py`): reads a PDF page by page and keeps every page's number,
  even blank pages, so page 3 is always page 3. It refuses scanned PDFs, because they have no text.
- **HtmlLoader** (`ingest/html_loader.py`): reads an official web page and keeps only the speech,
  skipping the menus, sidebars and buttons around it.
- **clean_pages** (`text/cleaning.py`): finds lines printed on most pages, such as running headers,
  and removes them from every page, then tidies each page with my Stage 1 `clean_text`.
- **chunk_document** (`text/chunking.py`): cuts each page into passages of a few whole sentences
  (80 words at most), repeating the last sentence of one passage at the start of the next. A passage
  never crosses a page, so its page number is exact.
- **The embedder** (`retrieval/embeddings.py`): the MiniLM model turns a piece of text into a list
  of 384 numbers, called a vector. Texts with similar meaning get vectors that point the same way.
- **NumpyVectorStore** (`retrieval/vector_store.py`): keeps all the vectors as rows of one big
  matrix. `matrix @ question_vector` gives the similarity of every passage in one step.
- **SemanticRetriever** (`retrieval/semantic.py`): puts it together. It embeds the passages once
  and the question each time, and returns the closest passages with their similarity.
- **Evaluation** (`evaluation/`): asks 33 golden questions and checks whether the right page comes
  back. `recall@5` is how often it's in the top 5; `MRR` is how near the top it is. Claude wrote
  the questions from the documents, at my request, before any search was run on them.

## Ideas I learned

- **Vectors and the dot product:** if every vector has length 1, multiplying them number by number
  and adding up gives their similarity: 1.0 for the same meaning, 0 for unrelated.
- **A matrix multiplication scores everything at once:** NumPy's `@` compares the question with
  every passage in a single step. There's no loop in my code.
- **Measuring instead of guessing:** recall@k and MRR turn "does it seem to work?" into numbers I
  can compare. A result only counts if both the document and the page are right.
- **Keeping questions back:** the dev questions are for improving the system, and the test
  questions are scored once at the end, to check the improvements are real.

## What was hardest, and how I got past it

Typing the code was hard. Twice my changes never reached the file: once the wrong file was open in
VS Code, and once it wasn't saved. I learned to check the tab name and the ● or × on the tab before
running the tests. From the vector store onwards I asked Claude to write the code and explain it,
which let me spend my time understanding the ideas instead of fighting the editor.

## What the scores taught me

The new method didn't win straight away. With 150-word passages, my Stage 1 keyword search beat
semantic search (0.82 vs 0.68). Shorter passages of 80 words fixed that on the dev questions, but
on the 11 kept-back test questions semantic search scored only 0.73 and keyword 0.64. The
improvement was partly
fitted to the dev questions. The answer key needed checking too: some documents repeat a fact on
two pages, and at first only one was accepted, which made the scores look worse (0.55) than they
were. Search also mixes up years: asked about the 2025 security budget, it
found the 2026 speech. We tried two fixes and neither was clearly better. So now I know: a number
only means something if it's measured on questions the system was never tuned on, and with only 33
questions, small differences are just noise.

## One thing I would do differently

I would write more test questions myself before tuning anything, with more of them in plain
English and more that name a specific year. 22 dev questions were too few to tell the experiments
apart, and the year problem only showed up in the questions we had kept back.
