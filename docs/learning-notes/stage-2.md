# Stage 2 learning note

## What each part does (one or two sentences each, in my own words)

- **load_budget / load_year_facts** (`ingest/tabular.py`): read the two CSV files into pandas tables and check them before anything else uses them. If a column is missing, a value isn't a number, a total doesn't equal recurrent + capital, or a row appears twice, they stop with a clear error instead of letting bad data through.
- **top_n** (`analysis/budget.py`): answers "which ministries got the most money in a given year?" It keeps only that year's rows, sorts them from biggest to smallest and returns the first few.
- **change_between** (`analysis/budget.py`): compares each ministry's budget in two years. It puts the two years side by side, like a VLOOKUP, and works out how much each one went up or down, in naira and in percent.
- **to_real_terms** (`analysis/budget.py`): turns every year's money into 2024 prices, using the inflation index (CPI), so years can be compared fairly. Without it, Police looked like it got a 38% raise from 2024 to 2026. In 2024 prices, it actually went down a little.
- **share_of_total / capital_vs_recurrent** (`analysis/budget.py`): `share_of_total` shows what slice of the whole federal budget each ministry gets. `capital_vs_recurrent` shows how much of a ministry's money goes on building things (capital) versus running costs like salaries (recurrent).
- **top_n_bar / ministry_trend** (`analysis/plots.py`): draw the charts. `top_n_bar` is a sideways bar chart of the biggest budgets in one year; `ministry_trend` shows one ministry's budget year by year. Both can show nominal money or 2024 prices.

## pandas and Python ideas I learned

- **Filtering rows**: `df[df["year"] == 2026]` keeps only the rows where the condition is true. Most of my functions start like this.
- **merge**: joins two tables on a shared column (here, the ministry name), the same idea as VLOOKUP in Excel. I used it to put 2024 and 2026 next to each other.
- **A dict as a lookup table, and `.copy()`**: I built `{year: cpi}` and used `.map()` to give every row its year's CPI. I worked on a copy so the original table wasn't changed by accident.

## What was hardest, and how I got past it

The hardest part was the small details around the code, not the code itself. In Task 5, I added a new import line but didn't delete the old one, so the checks failed. I learned that "replace this line" means delete the old line and write the new one. In Task 6, I left a `# noqa` comment behind that should have been removed. Understanding inflation was also new to me, and seeing the Police numbers side by side is what made it click. What helped most was running the tests after every small step: when something broke, I knew it was the last thing I changed.

## What the real budget data taught me

The numbers on paper don't tell the whole story. Many ministries' budgets grew a lot from 2024 to 2026, but prices also went up by about 40%, so some "raises" were really cuts. Police went from +37.7% to −2.2%, and Housing's cut got much deeper. I was also surprised that all 15 sector ministries together get only about 31% of the whole budget. And the approved 2026 budget (68.3 trillion naira) was about 10 trillion more than the president proposed in his speech. The real documents weren't clean either: the 2026 Act had conflicting figures for Police, Education and Health, and we had to decide which page to trust and write down why.

## One thing I would do differently

I would save my work and check it more often while I go. In Task 8, I thought I had finished part of the notebook, but it wasn't saved, so the work was lost. Next time I'll save, run the cells, and check that the file really changed before I say a step is done.
