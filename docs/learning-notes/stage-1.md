# Stage 1 learning note

## What each part does (one or two sentences each, in my own words)

- **TextLoader** (`ingest/text_loader.py`): TextLoader reads a .txt file from disk and turns it into a Document object that the rest of the program can work with. It's the front door: every other part starts from what TextLoader hands over.
- **clean_text** (`text/cleaning.py`): takes the messy text that TextLoader read and tidies it, so the later steps only see the real words of the speech. It removes layout noise: things that come from how the document was printed or saved, not from what was said. It doesn't change the words themselves, their capital letters or their punctuation.
- **split_sentences** (`text/sentences.py`): takes the cleaned text and cuts it into sentences. It turns each sentence into a Chunk: a small labelled piece that knows exactly where in the text it came from. Search works on these pieces, so a search result can show you one sentence, not the whole speech.
- **Word statistics** (`text/stats.py`): answers one question: "What is this document about?" It does that by breaking the text into words and counting them. It's made of 4 pieces that build on each other.
- **KeywordRetriever** (`retrieval/keyword.py`): is the search engine. You give it the sentences once. Then you can ask it a question like `education health`, and it gives back the best-matching sentences, ranked. Each result has a score and an explanation of why it matched.

## Python ideas I learned

- **try / except**: Try something, and handle the error if it fails. Used for falling back from UTF-8 to cp1252.
- **raise your own error**: Stop with a clear message instead of crashing, e.g. `raise DocumentLoadError("File not found: ...")`.
- **f-strings**: Put values inside text, e.g. `f"File is empty: {path}"`.

## What was hardest, and how I got past it

The hardest part was indentation. Twice my code broke with an IndentationError because a line had the wrong number of spaces, and once a whole function ended up inside another one. I learned that in Python the spaces aren't decoration; they decide which block a line belongs to. Now I check that every def starts at the left edge and that the code inside it is indented by 4 spaces.

## What the real budget speech taught me

My code passed all its tests on the sample speech, but on the real 2026 Budget Speech the top words included "pdf" and "december". The PDF's footer was being counted as part of the speech: 192 words of noise. I learned that tests only check the cases you thought of; real data shows you the ones you didn't. Now I'd always run my code on real data early and check whether the results make sense.

## One thing I would do differently

Next time I would run my code on real data much earlier. My tests all passed on the sample speech, but the real budget speech had footers, page numbers and numbered paragraphs that the sample didn't have. If I had tried the real speech after Task 4, I would have found these problems while I was still working on cleaning.
