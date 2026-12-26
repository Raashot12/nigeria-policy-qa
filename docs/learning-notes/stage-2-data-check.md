# Stage 2 data check: verify the budget figures against the source PDFs

Every number in `data/curated/fg_budget_by_ministry_2024_2026.csv` was taken from the official
Appropriation Acts. A script read 2025 and 2026; 2024 is a scanned document, so its rows were typed
by eye. This checklist is the human check that the numbers really match the printed pages.

## How to check a row

1. Open the PDF for that year in `data/raw/sources/`:
   `appropriation_2024.pdf`, `appropriation_2025.pdf` or `appropriation_2026.pdf`.
2. Go to the **PDF page** in the table (the page number your PDF viewer shows, not the number printed
   at the bottom of the page). For 2026 Education the figures are on the **bottom total line** of the
   agency table; for every other row they are on the first line under the column headings, or the
   bold total line just below it (they are the same).
3. Compare the four numbers: personnel, overhead, capital, total.
4. If they match, change `[ ]` to `[x]`. If anything differs, write the number you see next to it.

The dataset's `recurrent` column is personnel + overhead, and its `total` is recurrent + capital.

## Rows to check

| # | Year | Ministry | Why this row | PDF page | Personnel | Overhead | Capital | Total | Checked |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2024 | Defence | every 2024 row (scanned, typed by eye) | 60 | 1,172,951,223,939 | 135,542,547,127 | 339,286,557,299 | 1,647,780,328,365 | [x] |
| 2 | 2024 | Interior | every 2024 row (scanned, typed by eye) | 298 | 321,330,667,792 | 41,220,945,354 | 109,120,117,161 | 471,671,730,307 | [x] |
| 3 | 2024 | Police | every 2024 row (scanned, typed by eye) | 332 | 806,721,883,812 | 62,398,783,302 | 100,529,422,251 | 969,650,089,365 | [x] |
| 4 | 2024 | Agriculture | every 2024 row (scanned, typed by eye) | 437 | 102,095,837,608 | 8,152,441,260 | 886,652,814,701 | 996,901,093,569 | [x] |
| 5 | 2024 | Transport | every 2024 row (scanned, typed by eye) | 872 | 17,717,200,725 | 1,165,821,808 | 91,175,298,776 | 110,058,321,309 | [x] |
| 6 | 2024 | Power | every 2024 row (scanned, typed by eye) | 909 | 4,593,553,926 | 2,624,569,400 | 411,154,418,655 | 418,372,541,981 | [x] |
| 7 | 2024 | Works | every 2024 row (scanned, typed by eye) | 979 | 16,679,450,852 | 22,695,326,552 | 987,289,797,899 | 1,026,664,575,303 | [x] |
| 8 | 2024 | Housing | every 2024 row (scanned, typed by eye) | 1093 | 2,303,149,108 | 682,686,111 | 165,842,734,312 | 168,828,569,531 | [x] |
| 9 | 2024 | Water Resources | every 2024 row (scanned, typed by eye) | 1133 | 13,041,055,376 | 1,858,395,467 | 281,741,625,800 | 296,641,076,643 | [x] |
| 10 | 2024 | Justice | every 2024 row (scanned, typed by eye) | 1231 | 40,357,740,983 | 13,100,468,168 | 34,860,593,565 | 88,318,802,716 | [x] |
| 11 | 2024 | Youth | every 2024 row (scanned, typed by eye) | 1265 | 164,507,218,066 | 36,960,236,686 | 14,417,024,381 | 215,884,479,133 | [x] |
| 12 | 2024 | Education | every 2024 row (scanned, typed by eye) | 1294 | 1,036,484,193,887 | 72,124,230,514 | 480,781,350,182 | 1,589,389,774,583 | [x] |
| 13 | 2024 | Health | every 2024 row (scanned, typed by eye) | 1678 | 771,558,140,429 | 21,756,304,848 | 542,949,337,824 | 1,336,263,783,101 | [x] |
| 14 | 2024 | Environment | every 2024 row (scanned, typed by eye) | 1879 | 28,747,803,449 | 3,784,883,219 | 78,324,990,092 | 110,857,676,760 | [x] |
| 15 | 2024 | Humanitarian Affairs | every 2024 row (scanned, typed by eye) | 1943 | 133,919,613,639 | 3,368,140,867 | 125,541,543,215 | 262,829,297,721 | [x] |
| 16 | 2025 | Defence | largest in 2025 | 29 | 2,146,888,004,302 | 344,179,689,031 | 604,917,085,118 | 3,095,984,778,451 | [x] |
| 17 | 2025 | Justice | smallest in 2025 | 1349 | 69,116,941,460 | 18,890,491,835 | 48,650,217,843 | 136,657,651,138 | [x] |
| 18 | 2025 | Agriculture | renamed since 2024 | 428 | 141,618,260,036 | 13,737,355,394 | 2,063,084,583,650 | 2,218,440,199,080 | [x] |
| 19 | 2025 | Education | longest table (147 agencies) | 1419 | 1,533,035,999,740 | 123,294,832,092 | 938,579,290,026 | 2,594,910,121,858 | [x] |
| 20 | 2025 | Water Resources | spot check | 1231 | 18,739,129,283 | 4,013,360,542 | 615,861,698,767 | 638,614,188,592 | [x] |
| 21 | 2026 | Works | largest in 2026 | 1523 | 12,583,877,524 | 35,525,820,451 | 3,542,514,402,572 | 3,590,624,100,547 | [x] |
| 22 | 2026 | Housing | smallest in 2026 | 1603 | 8,229,652,078 | 2,953,391,993 | 134,129,545,275 | 145,312,589,346 | [x] |
| 23 | 2026 | Agriculture | renamed since 2024 | 514 | 136,264,346,724 | 11,256,793,867 | 3,427,147,237,462 | 3,574,668,378,053 | [x] |
| 24 | 2026 | Police | your ruling: ministry line (the total line has a 4 bn misprint) | 358 | 1,189,865,619,348 | 83,582,667,096 | 61,463,608,673 | 1,334,911,895,117 | [x] |
| 25 | 2026 | Education | your ruling: bottom total line, not the top ministry line | 1853 | 1,739,851,417,475 | 132,292,767,268 | 686,467,403,840 | 2,558,611,588,582 | [x] |
| 26 | 2026 | Health | your ruling: ministry line (agencies add up to 1 bn less) | 2269 | 1,200,727,311,932 | 54,649,208,124 | 1,250,780,613,295 | 2,506,157,133,351 | [x] |

**Result (2026-12-26): all 26 rows checked by the owner against the PDFs: all match.**

## When you're done

Tell Claude the result: "all match", or the rows that differ. Any difference is fixed in the source
files, the script is re-run, and the row is checked again.
