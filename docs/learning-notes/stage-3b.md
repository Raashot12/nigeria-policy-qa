# Stage 3b learning note

## What each part does (one or two sentences each, in my own words)

- **LangChain:** a popular Python toolkit with ready-made parts for apps that answer questions from
  documents. In this stage the same search and answers were built a second time with its parts, to
  compare them with the version we built by hand.
- **The LangChain index** (`integrations/langchain/index.py`): reads the same six documents, cuts them
  into passages of up to 500 characters, turns each one into a vector with the same MiniLM model, and
  saves them apart from our own index.
- **The LangChain search** (`integrations/langchain/retriever.py`): runs its vector search and its
  BM25 keyword search and merges the two rankings, the same idea as our hybrid search.
- **The LangChain chain** (`integrations/langchain/chain.py`): joins the steps with `|`, so each one
  hands its result to the next: prompt, then Claude, then a check that the reply is finished, then the text.
- **The switch** (`POLICY_QA_BACKEND`): `handmade` or `langchain`. LangChain is an optional install, and
  everything else works without it.

## Ideas I learned

- **A fair comparison changes one thing at a time.** Both versions used the same documents, questions,
  prompt, Claude settings and answer checks. So a difference had to come from how each one reads, splits
  and searches the documents.
- **Default settings are decisions too.** LangChain's keyword search splits text only on
  spaces, so "defence" doesn't match "Defence", and "security?" doesn't match "security". Nothing crashed and no warning appeared. It just
  answered "Not found" to questions the documents do answer.
- **Where you cut a passage matters.** Cutting by characters separated a list of food prices from the
  date it belonged to. The answer was right, but the figure check refused it, because the source it
  cited no longer contained the year.
- **A setting belongs to the thing it was chosen on.** The 0.47 "not found" limit was chosen on our
  passages. On LangChain's passages it blocked a question that has an answer.
- **Keep a dependency in one place.** Only one folder may import LangChain, and an automatic check
  enforces that. It can be removed without touching the rest.

## What the scores taught me

LangChain's search beat ours on the 22 dev questions (the right page in the top 5 for 0.91 of them,
against 0.86). On the 11 kept-back test questions it lost, 0.45 against 0.73, and it answered 8 correctly
against our 10. The dev search scores alone pointed the other way, which is why
some questions must be kept back until the end.

The final review corrected me twice. I had blamed capital letters alone, but testing that one change
showed it didn't fix the search: punctuation mattered too. And I had called the test questions unseen,
when three of them were part of the reason we built hybrid search. An explanation is a guess until it
has been tested.

It isn't proof that LangChain is worse. The gap is 3 questions out of 33, each asked once, and we compared
its default settings with a pipeline tuned on these documents.

## What LangChain gave us, and what it cost

It needed about half the code: 234 lines against 475. But building ours by hand first is what made its
mistakes easy to find, because we knew what each step should do. It also brings many more packages, and one
of them, `langchain-community`, is being retired by the people who maintain it.

## The decision

Stage 4 will use our own version. It got more answers right on both sets of questions, it is smaller to install, and we understand every part of it. The LangChain version stays as an option.

## One thing I would do differently

I would write more test questions before comparing two systems. With 11, one question moves the score by
0.09, and now that they have been used, a tuned LangChain version would need new questions for a fair test.
