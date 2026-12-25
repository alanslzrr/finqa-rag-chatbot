# Evaluation method

## Data and splits

FinQA is downloaded from commit `0f16e28` of its public repository and checked against SHA-256 sums. It has 8,281 questions written from 2,789 distinct pages: 6,251 in train, 883 in dev and 1,147 in test. No page appears in two splits.

The search corpus is always every page of the three splits. The dev split was used for every choice described below. The test split was scored after those choices were fixed.

The retrieval on the test split was run twice. The second run followed a correction in the cleaning of question texts, which applies to all splits. No retrieval setting changed between the two runs, and no mean moved by more than 0.2 points. The published figures are those of the second run.

Three artefacts of the release are handled when it is parsed:

- One record per question repeats the whole page. Pages are kept once.
- The normalised `table` field writes a nil dash as `2014`, the code point of the em dash, and merges some header rows. The printed cells in `table_ori` are used instead.
- Apostrophes and quotes appear as `2019s`, `201c` and `201d`. They are restored in pages and questions, except the apostrophe of plural possessives, which stays as `2019` (`stockholders 2019 equity`). Dashes in running text appear as `2013` and `2014` and are left alone, because they cannot be told apart from years.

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

The first six conditions use the same random sample of 120 test questions (seed 2026). The last one was run on 30 dev questions only.

| Condition | Context | Prompt and tools |
| --- | --- | --- |
| `gold-page` | The gold page, whole | New prompt, calculator |
| `gold-page-cut` | The gold page as the original wrote it, cut to 1,500 characters | New prompt, calculator |
| `original` | Two documents from the original retrieval, cut to 1,500 characters | Original prompt |
| `retrieved` | Three pages from the hybrid retriever, whole | New prompt, calculator |
| `retrieved-company` | The same, searching only the company's filings | New prompt, calculator |
| `absent` | Three pages from the hybrid retriever after removing the gold page | New prompt, calculator |
| `gold-page-no-calculator` | The gold page, whole | New prompt without the calculator rule, no calculator |

`gold-page` against `gold-page-cut` isolates the effect of the cut. `original` against `retrieved` compares the two complete pipelines. `gold-page` against `gold-page-no-calculator` isolates the effect of the calculator: the tool is not offered and the rule that requires it is left out of the prompt. One line is added to the original prompt asking for a final `Final answer:` line, so that its free text can be scored like the others.

An earlier run without the calculator kept the rule in the prompt. The model then called the missing calculator in 2 of the 30 questions and the quote tool in 10, and 23 answers were correct. It was replaced by the present run, which has 22 correct answers and no tool call. With the calculator 23 are correct. A repeat of `gold-page` on the same 30 questions gave the same outcome for each of them. That repeat is not stored.

### Scoring

The answer is the last `Final answer:` line. It is correct when it matches the result of the annotated program (`exe_ans`) or the annotator's written answer. Two references are used because they disagree in some records.

- **Tolerance.** Relative error of at most 1 %, or a prediction that equals the reference rounded to the decimals printed, with at least two significant digits. The summary also reports accuracy with a tolerance of 0.1 %.
- **Percentages.** FinQA stores 12.6 % as `0.126` or `12.6`. A factor of 100 is accepted only when the prediction, the written answer or the question is a percentage.
- **Scale.** A prediction that names its scale is converted to a unit that the question or the gold page states. "$1.2 billion" matches `1200` when they state millions, as in "(in millions)". It does not match when they state only thousands. If they state several units, each of them is accepted. If they state none, or the page gives a unit only next to single amounts ("$1.4 billion"), plain figures are accepted too. A bare number never receives a factor of 1,000.
- **Sign.** It must match, except when the question states the direction ("decrease", "decline").
- **Other outcomes.** "Not found" is an abstention. A response without a final line is an abstention when its last paragraph declines to answer (35 responses, all of the original pipeline). Otherwise it is unparsed and counts as wrong. A failed model call is an error and counts as wrong.

The rules are unit-tested in `tests/test_numeric.py`. Responses are stored in full in `results/answers_test.jsonl`, and `finqa-rag report` scores them again from the text.

**Correction of the scale rule.** The first version of the rule accepted any scale word, including a wrong one. The stored responses were scored again with the rule above. One question changed, `AWK/2012/page_117.pdf-3`, in two conditions. It asks for a change in millions, and the reference is 40264, in thousands. The page extract omits the unit, and the model answered "0.04 million". Correct answers went from 92 to 91 of 120 in `gold-page` (76.7 % to 75.8 %) and from 77 to 76 in `retrieved-company` (64.2 % to 63.3 %). Over the six conditions they went from 275 to 273 of 720. No dev answer changed.

### Model

`qwen3.5:9b` through Ollama, without reasoning output, temperature 0 and a fixed seed. Ollama served the MLX build for Apple Silicon. On other platforms the same tag can give a different build, with other answers. The digest, server version, options, library versions and hardware are recorded in `results/answers_test.json`. A single sample per question was generated, so the intervals cover the choice of questions and not variation between runs.

Latency is the time the server spent reading the prompt and generating, added over the model calls of a question. It comes from the counters of Ollama and leaves out time waiting for other requests, because the server was shared during the evaluation. The laptop was also running other work, which can only make the figures higher. Search takes a few milliseconds (`search_latency_ms` in `results/retrieval_test.json`).

### Error analysis

Failures of the `retrieved` condition are attributed automatically. When the gold page is not among the three retrieved, retrieval failed. When it is, the outcome of `gold-page` on the same question tells whether the model also fails with that page alone or only when two other pages are present.

The failures of `gold-page` and the questions lost only because of the other two pages were read one by one next to the page and the reference program, and received one cause each. `results/error_analysis.json` lists them with a note, and `finqa-rag report` stops if a list does not match the questions that failed. The same file explains the answers of `absent` that are correct without the gold page, and the report checks that list too. The causes come from a single reading without a second reviewer. The accuracy figures are not corrected for the questions classed as faulty or ambiguous.
