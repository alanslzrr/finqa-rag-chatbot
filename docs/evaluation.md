# Evaluation method

## Data and splits

FinQA is downloaded from commit `0f16e28` of its public repository and checked against SHA-256 sums. It has 8,281 questions written from 2,789 distinct pages: 6,251 in train, 883 in dev and 1,147 in test. No page appears in two splits.

The search corpus is always every page of the three splits. The dev split was used for every choice described below. The test split was scored after those choices were fixed.

Three artefacts of the release are handled when it is parsed:

- One record per question repeats the whole page. Pages are kept once.
- The normalised `table` field writes a nil dash as `2014`, the code point of the em dash, and merges some header rows. The printed cells in `table_ori` are used instead.
- Apostrophes and quotes appear as `2019s`, `201c` and `201d`. They are restored in pages and questions. Dashes in running text appear as `2013` and `2014` and are left alone, because they cannot be told apart from years.

## Retrieval

A page counts as found when it is the page the question was written from. Recall@k and MRR are computed at page level, with ranks beyond 100 counted as misses. Intervals are 95 % percentile bootstraps with 2,000 resamples of pages, not questions, because questions about the same page are not independent.

**Why open retrieval is hard here.** FinQA annotators wrote each question with the page in view. Many questions do not name the company ("what is the percentage increase in interest expense?") and fit pages of several filings. Consecutive annual reports also print the same figures: the 2016 report contains the 2015 column. Only the original page counts as correct, so recall is a lower bound on finding a usable page.

The *company given* rows restrict the search to the ticker of the gold page. This is information the question often lacks and a user of the assistant can supply in the settings panel. It is not a like-for-like comparison with open search.

### Choices made on dev

`results/retrieval_dev.json` holds the whole grid.

| Choice | Options compared | Kept |
| --- | --- | --- |
| Text unit size | 80, 120, 200, 300 words | 200 words |
| Filing header (ticker and year) in each unit | with, without | with |
| Dense model | all-mpnet-base-v2, bge-base-en-v1.5, bge-small-en-v1.5 | bge-small-en-v1.5 |
| Fusion | standard score, reciprocal rank | standard score |
| Dense weight | 0.25, 0.5, 1.0 | 0.5 |

Several neighbouring options are within one or two points of each other, which is inside the sampling error of 883 questions. bge-small was preferred to bge-base because fusion reached the same MRR (0.605 and 0.607) with a smaller model.

### The original pipeline as baseline

`finqa_rag/evaluation/original.py` reproduces the first version of this chatbot: one document per question, opening text before the table, the document embedded whole with all-mpnet-base-v2, and the two nearest documents cut to 1,500 characters. Its document texts, prompt and system message were compared with the output of the original code for all 8,281 records and are identical.

Two defects explain its recall. all-mpnet-base-v2 reads at most 384 tokens, so the vector of a long page often does not cover its table. A page with several questions also occupies several positions of the ranking.

## Answers

### Conditions

Each condition uses the same random sample of test questions (seed 2026).

| Condition | Context | Prompt and tools |
| --- | --- | --- |
| `gold-page` | The gold page, whole | New prompt, calculator |
| `gold-page-cut` | The gold page as the original wrote it, cut to 1,500 characters | New prompt, calculator |
| `original` | Two documents from the original retrieval, cut to 1,500 characters | Original prompt |
| `retrieved` | Three pages from the hybrid retriever, whole | New prompt, calculator |
| `retrieved-company` | The same, searching only the company's filings | New prompt, calculator |
| `absent` | Three pages from the hybrid retriever after removing the gold page | New prompt, calculator |

`gold-page` against `gold-page-cut` isolates the effect of the cut. `original` against `retrieved` compares the two complete pipelines. One line is added to the original prompt asking for a final `Final answer:` line, so that its free text can be scored like the others.

### Scoring

The answer is the last `Final answer:` line. It is correct when it matches the result of the annotated program (`exe_ans`) or the annotator's written answer. Two references are used because they disagree in some records.

- **Tolerance.** Relative error of at most 1 %, or a prediction that equals the reference rounded to the decimals printed, with at least two significant digits. The summary also reports accuracy with a tolerance of 0.1 %.
- **Percentages.** FinQA stores 12.6 % as `0.126` or `12.6`. A factor of 100 is accepted only when the prediction, the written answer or the question is a percentage.
- **Scale.** "$1.2 billion" matches `1200` from a table in millions because the prediction names its scale. A bare number never receives a factor of 1,000.
- **Sign.** It must match, except when the question states the direction ("decrease", "decline").
- **Other outcomes.** "Not found" is an abstention. A missing final line is unparsed and counts as wrong. A failed model call is an error and counts as wrong.

The rules are unit-tested in `tests/test_numeric.py`. Responses are stored in full in `results/answers_test.jsonl`, and `finqa-rag report` scores them again from the text.

### Model

`qwen3.5:9b` through Ollama, without reasoning output, temperature 0 and a fixed seed. The digest, server version, options, library versions and hardware are recorded in `results/answers_test.json`. A single sample per question was generated, so the intervals cover the choice of questions and not variation between runs.

Latency is the time the server spent reading the prompt and generating, added over the model calls of a question. It comes from the counters of Ollama and leaves out time waiting for other requests, because the server was shared during the evaluation. The laptop was also running other work, which can only make the figures higher. Search takes a few milliseconds (`search_latency_ms` in `results/retrieval_test.json`).

### Error analysis

Failures of the `retrieved` condition are attributed automatically. When the gold page is not among the three retrieved, retrieval failed. When it is, the outcome of `gold-page` on the same question tells whether the model also fails with that page alone or only when two other pages are present.

The failures of `gold-page` and the questions lost only because of the other two pages were read one by one next to the page and the reference program, and received one cause each. `results/error_analysis.json` lists them with a note, and `finqa-rag report` stops if a list does not match the questions that failed. The same file explains the 15 answers of `absent` that are correct without the gold page. The causes come from a single reading without a second reviewer. The accuracy figures are not corrected for the questions classed as faulty or ambiguous.
