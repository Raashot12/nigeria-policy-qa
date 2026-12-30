# Stage 3 part 2 learning note

## What each part does (one or two sentences each, in my own words)

- **The prompt** (`generation/prompts.py`): gives the model rules and the passages search found,
  each with a number, then the question. The rules say: answer only from these sources, cite each
  one as [n], only use figures for the year I ask about, and if the answer isn't there, say exactly
  "Not found in the provided documents."
- **The Claude client** (`generation/llm.py`): sends the prompt to Claude through Anthropic's
  official Python library and returns the text. If anything goes wrong (not signed in, no internet,
  a wrong model name) it gives one clear line telling me what to do, instead of a crash.
- **Checking citations** (`generation/answer.py`): finds every [n] in the answer and checks that
  it points to a passage that was really sent. An answer with no citation, or with a made-up number
  like [9] when only 8 passages were sent, is marked "unverified" and never shown as an answer.
  A year in brackets like [2025] is not mistaken for a citation.
- **`policy-qa ask`** (`pipeline.ask`): searches for the 20 closest passages. If even the best one is
  a poor match (below 0.47), it says "Not found" without calling the model, which costs nothing.
  Otherwise it builds the prompt, asks Claude and checks the answer.
- **`policy-qa eval --answers`** (`evaluation/answers.py`): asks every golden question, then checks
  whether each answer contains the expected figure and cites the right page. It also asks 8
  questions the documents can't answer, to check that the system says "Not found" instead of
  inventing something. It shows the cost and asks me before spending any money.

## Ideas I learned

- **RAG (retrieval-augmented generation):** first find the relevant passages (retrieval), then let a
  language model write the answer from only those passages (generation). The model reads; it
  doesn't remember.
- **Don't trust the model, check it:** the model writes the citations, but our own code checks every
  one against what was actually sent before showing the answer.
- **"Not found" is a good answer:** for a budget tool, a confident made-up figure is worse than no
  answer. Unanswerable test questions measure this.
- **Using an API costs money:** each question costs a few cents, so tests use a fake model, and
  every real run needs my approval. Keys and sign-ins stay out of the project, so nothing secret
  ends up on GitHub.

## What was hardest, and how I got past it

Signing in was the hardest part. The Claude API needs a Console account, which is separate from
claude.ai. On Windows, Anthropic's `ant` tool had to be installed with Go, and being signed in
in my browser wasn't enough: `ant auth login` needed its own approval. The first real question
then came back "Not found", which looked like a failure. Instead of guessing, we checked what
search had handed the model. The answer wasn't among the passages, so the model was right not to
make one up.

## What the scores taught me

The answering step behaved safely in what we measured. In 39 real answers, no citation failed the
check, every answer cited at least one right page, and all 8 unanswerable questions got
"Not found", even the wrong-year ones. The final review taught me to say exactly what was
measured. The citation check proves each [n] points to a passage that was sent, not that every
sentence is supported. Our first matcher was also loose ("1.84" also matched "11.84"). So we
added a figure check (every number in an answer must be in a passage it cites), made the matcher
stricter, and paid to re-score, saving every answer so they could be read. The honest numbers were
0.91 on dev (0.95 before) and still 0.73 on test, and the figure check flagged nothing.

Giving the model 20 passages instead of 8 raised the dev score from 0.82 to 0.95 (first scoring).
On the kept-back test questions it scored 0.73: the dev numbers flattered the system again, just as
in part 1. Almost every miss was a passage that search didn't find, so the next improvements belong
in search, not in the prompt.

## One thing I would do differently

I would improve search before adding the language model, for example by trying hybrid search
(keywords plus meaning). Every wrong answer in part 2 started with search missing the right
passage, and no prompt can fix a passage the model never sees.

## Hybrid search (added after part 2)

**What it does:** search now runs two methods and merges them. Semantic search finds the same
*meaning* in different words. BM25 finds exact *words*, and gives a rare, telling word like "GIFMIS"
more weight than a common one like "budget". Rank fusion (RRF) merges the two lists using only
each passage's rank: a passage scores 1/(60 + rank) from each method that found it, so passages near
the top of both lists win. Each result says why it was found, for example "semantic #4, bm25 #1".

**What I learned:**
- **Two methods can be better than one**, because they make different mistakes. Semantic search
  missed the exact deadline in the Call Circular, and BM25 found it by its unusual words.
- **Scores on different scales can't simply be added**: a similarity runs from 0 to 1, a BM25 score
  has no upper limit. RRF avoids the problem by using ranks instead of scores.
- **Don't tune to a handful of questions:** we used the standard settings (k1 = 1.5, b = 0.75,
  k = 60) instead of adjusting them until our 22 dev questions looked good.

**What the scores taught me:** on the kept-back test questions, correct answers went from 8 to 10 of
11. The question from our very first demo, the 2025 security budget, is now answered. But the
review taught me to look at losses as well as gains. Hybrid search made one question worse (q04's
right page fell from 5th to 30th, out of the model's view), and my first write-up blamed the
answer key instead. An improvement is only honest if you also report what got worse.
