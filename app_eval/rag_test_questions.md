# RAG test questions (ours)

Questions to try while developing the PDF / RAG side of the agent. They have
no answer key yet.

| # | Question | What it tests |
|---|---|---|
| 1 | Give me all business risks related to Apple. | Retrieving one category of risk (business) from one company's 10-K, without pulling in unrelated risk types. |
| 2 | Give me all risks related to Apple. | Breadth: "all" covers the whole Risk Factors section, which is long and won't fit in a few chunks. Needs coverage, not just the top few matches. |
| 3 | Give me all risks related to Apple, Google. | Multiple companies at once: retrieve from each company's filings separately and keep them apart in the answer ("Google" means Alphabet / GOOGL). |
| 4 | Give me all financial risks related to Apple. | A different category filter on the same section as #1, so it shows whether retrieval tells the categories apart. |

Open points these questions raise (decide with the PDF tools design, DESIGN §9.1–9.2):
- Which fiscal year to use when none is given (latest 10-K, or both FY2024 and FY2025).
- How to answer "all" when the full list is longer than a reasonable answer (summarise by category, or list every heading).
- How "business" vs "financial" risk is decided, since the 10-Ks group risk factors under their own headings.
