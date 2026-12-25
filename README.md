# FinQA RAG chatbot

[![CI](https://github.com/alanslzrr/finqa-rag-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/alanslzrr/finqa-rag-chatbot/actions/workflows/ci.yml)

**Answers about annual reports, with the calculation and the pages behind them.**

This project comes from the need to find a figure in long financial reports and to be able to check it. Its main value is verifiable answers: each one shows the pages that it used and the calculation that it made, and the language model runs on the user's own computer.

The assistant works on annual report pages from [FinQA](https://github.com/czyssrs/FinQA). It retrieves whole filing pages with a hybrid of BM25 and dense search, answers with a local model served by Ollama, does arithmetic through a calculator tool and shows the pages it used. A second tool fetches live stock quotes from Finnhub when a key is configured.

**Technologies:** Python 3.12, sentence-transformers, PyTorch, bm25s, NumPy, Ollama, HTTPX, Pydantic, Chainlit, Matplotlib, uv, pytest, Ruff, mypy, GitHub Actions.

<!-- corpus:start -->
The corpus has 2,789 distinct pages from 799 annual reports of 137 US public companies, from 1999 to 2019.
<!-- corpus:end -->

The repository includes the evaluation: page-level retrieval on the full FinQA test split and numeric accuracy of the local model with different contexts, with every response stored.

![Answer about JPMorgan Chase's 2010 annual report with its calculation and sources; the page with the cited figures is open beside it](docs/images/chat-answer.png)

## Results

### Retrieval

<!-- retrieval:start -->
All 1,147 test questions, searched against the 2,789 pages of the three splits. Values are percentages (MRR is a fraction) with 95 % bootstrap intervals over pages.

| Retrieval | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original: all-mpnet-base-v2, one uncut document per question | 10.0 (7.8-12.4) | 11.8 (9.4-14.2) | 15.6 (12.8-18.4) | 21.2 (18.0-24.5) | 0.130 (0.108-0.154) |
| all-mpnet-base-v2, units | 21.9 (18.8-25.0) | 36.3 (32.6-39.9) | 41.6 (37.9-45.3) | 51.2 (47.5-54.8) | 0.318 (0.289-0.348) |
| bge-small-en-v1.5, units | 35.9 (32.7-39.1) | 52.3 (48.5-56.0) | 59.9 (56.2-63.6) | 67.8 (64.5-71.1) | 0.468 (0.437-0.497) |
| BM25, units | 47.3 (43.7-51.2) | 65.1 (61.6-68.6) | 72.3 (69.1-75.5) | 80.0 (77.2-82.7) | 0.586 (0.554-0.617) |
| BM25 + bge-small, units | 49.5 (45.9-53.2) | 67.1 (63.6-70.6) | 74.3 (71.0-77.3) | 82.1 (79.4-84.8) | 0.609 (0.578-0.639) |
| BM25 + bge-small, units, company given | 70.2 (66.6-73.6) | 90.6 (88.5-92.5) | 96.1 (94.6-97.5) | 99.0 (98.2-99.6) | 0.810 (0.787-0.833) |

The hybrid index places the source page among the first three for 67.1 % of the questions, against 11.8 % for the index of the original version. Many FinQA questions do not name the company they refer to. When it is given, the figure is 90.6 %.
<!-- retrieval:end -->

### Answers

<!-- answers:start -->
The same 120 test questions, chosen at random with a fixed seed, were asked in 6 conditions to `qwen3.5:9b`. Ollama served its MLX build, digest `d63f830f28d5`. An answer is correct when it is within 1 % of the FinQA reference or equals it after rounding. *Wrong* includes answers that neither give a final figure nor decline to answer. The *gold page* is the page from which the question was written. Latency is the time the model needed on an Apple M4 Pro with 24 GB of memory.

| Context | Accuracy | Abstained | Wrong | Gold page in context | Latency, median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gold page given, whole | 75.8 (67.7-83.2) | 7.5 | 16.7 | 100 % | 4.9 s / 7.5 s |
| Gold page given, cut to 1,500 characters | 25.8 (17.8-34.4) | 60.0 | 14.2 | 100 % | 2.8 s / 5.6 s |
| Original pipeline: dense top 2, cut to 1,500 characters | 6.7 (2.5-11.4) | 73.3 | 20.0 | 13 % | 4.5 s / 7.6 s |
| Hybrid top 3, whole pages | 43.3 (34.7-52.0) | 19.2 | 37.5 | 67 % | 9.5 s / 14.7 s |
| Hybrid top 3, whole pages, company given | 63.3 (54.8-72.0) | 11.7 | 25.0 | 87 % | 10.2 s / 13.7 s |
| Hybrid top 3 with the gold page removed | 12.5 (7.0-18.5) | 46.7 | 40.8 | 0 % | 10.8 s / 14.3 s |
<!-- answers:end -->

![Share of correct, abstained and wrong answers in each condition](docs/images/answers.png)

<!-- comparisons:start -->
| Paired comparison, same questions | Difference in accuracy, points |
| --- | ---: |
| Whole page instead of the 1,500-character cut, gold page given | +50.0 (+40.2 to +60.2) |
| New pipeline instead of the original | +36.7 (+27.0 to +45.8) |
| Company given instead of open search | +20.0 (+12.2 to +27.7) |
<!-- comparisons:end -->

<!-- findings:start -->
- **Cutting the page is the largest loss.** With the same gold page, accuracy is 75.8 % when the model reads it whole and 25.8 % when it reads the 1,500-character extract used by the original version. In the whole test split that cut removes the table completely in 430 of the 864 questions whose evidence is in a table ([`results/corpus.json`](results/corpus.json)).
- **The new pipeline answers more questions, and also gives more wrong answers.** It is correct in 43.3 % of the cases against 6.7 %. The original abstains in 73.3 %, so its share of wrong answers is lower: 20.0 % against 37.5 %.
- **Abstention is unreliable.** When the gold page is removed from the search, the assistant reports that the answer is not found in 46.7 % of the cases and gives a wrong one in 40.8 %. The other 12.5 % are correct. In 6 of those 15 cases another page prints the same figures; in the other 9 the result agrees although the figures are different ([`results/error_analysis.json`](results/error_analysis.json)).
- **The calculator made little difference to accuracy.** On 30 dev questions with the gold page, 23 answers were correct with it and 22 without it, using a prompt that does not mention it. The outcome changed in 3 questions, too few to separate the two: 2 were correct only with the calculator and 1 only without it ([`results/answers_dev.json`](results/answers_dev.json)). It is kept because it shows the operands of each result.
<!-- findings:end -->

## How it works

```mermaid
flowchart LR
  subgraph Preparation
    A[FinQA, pinned commit] --> B[Distinct pages]
    B --> C[Units: whole table,<br/>200-word text windows]
    C --> D[(BM25 and vectors)]
  end
  subgraph Question
    Q[Question and optional<br/>company or year] --> R[Score units]
    D --> R
    R --> P[Best unit per page,<br/>fused score, top 3 pages]
    P --> M[Local model<br/>via Ollama]
    M <--> T[Tools: calculate,<br/>live quote]
    M --> U[Answer, calculations<br/>and source pages]
  end
```

A page is indexed as one unit with its whole table and a few text windows made of whole sentences. Each unit carries the id of its parent page. Units are only searched: the model always receives the complete pages, so a table is never cut.

| Module | Responsibility |
| --- | --- |
| [`data`](src/finqa_rag/data) | Pinned download with checksums, pages and questions |
| [`chunking.py`](src/finqa_rag/chunking.py) | Table and text units with their parent page |
| [`retrieval`](src/finqa_rag/retrieval) | BM25, embeddings, fusion, index files, company and year scope |
| [`generation`](src/finqa_rag/generation) | Prompt, streaming Ollama client with timeouts, bounded tool loop, operand check |
| [`tools`](src/finqa_rag/tools) | Exact calculator and Finnhub quote |
| [`ui`](src/finqa_rag/ui) | Chainlit interface |
| [`evaluation`](src/finqa_rag/evaluation) | Metrics, answer scoring, the original pipeline as baseline, report |

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/) and about 8 GB of free memory for the model.

```bash
ollama pull qwen3.5:9b          # 6.6 to 7.6 GB, depending on the platform
uv sync                         # Python 3.12 and locked dependencies
uv run finqa-rag download       # FinQA, 104 MB, verified by checksum
uv run finqa-rag index          # embeds the tables and text windows of all pages
uv run finqa-rag ui             # http://localhost:8000
```

Ollama serves different builds of this model. The evaluation used the MLX build on Apple Silicon, with the digest given above. Answers can differ with another build.

A question can also be asked in the terminal:

```bash
uv run finqa-rag ask "What was the percentage change in Union Pacific's accrued wages and vacation from 2007 to 2008?"
uv run finqa-rag ask "What was the percentage change in trading assets in debt and equity instruments between 2009 and 2010?" --company JPM --year 2010
```

Every setting has a default. To change one, copy [`.env.example`](.env.example) to `.env`. `FINNHUB_API_KEY` enables live quotes; without it the tool returns that quotes are disabled and the assistant says so.

The settings panel limits the search to one company, one year or both:

<img src="docs/images/chat-scope.png" width="520" alt="Settings panel with the company JPM and the annual report 2010 selected">

## Evaluation

```bash
uv run finqa-rag evaluate corpus                       # duplicates, cut tables, label noise
uv run finqa-rag evaluate retrieval --split dev        # grid behind the defaults
uv run finqa-rag evaluate retrieval --split test       # table above
uv run finqa-rag evaluate answers --split test --sample 120   # resumable, needs Ollama
uv run finqa-rag report                                # scores the stored files again and fills this README
```

Choices were made on the dev split; the test split was scored with the result. The stored answers are complete, so a new run of the answers needs its own folder (`--output-dir <folder>`). `report` needs the downloaded data and no model. It writes every measured figure of this README. [docs/evaluation.md](docs/evaluation.md) describes the conditions, the scoring rules, the reproduced original pipeline and the known problems of the data. Raw outputs are in [`results`](results): the rank of every test question, every model response with its tool calls, and the model digest, versions, seed and hardware.

## Error analysis

Causes of the questions that the three-page condition does not answer, obtained by comparing it with the gold-page condition on the same questions:

<!-- failures:start -->
| Three retrieved pages, questions not answered | Abstained | Wrong |
| --- | ---: | ---: |
| Gold page not among the three retrieved | 15 | 20 |
| Gold page retrieved, also failed when it is the only page | 6 | 10 |
| Gold page retrieved, correct when it is the only page | 2 | 15 |
<!-- failures:end -->

The questions lost only because of the extra pages, and the failures when the gold page is given, were read next to the page and the reference program. [`results/error_analysis.json`](results/error_analysis.json) has one note per case.

<!-- lost:start -->
| Correct with the gold page alone, not answered with three pages | Cases |
| --- | ---: |
| Used a figure of another company | 5 |
| Used a figure from another annual report of the same company | 5 |
| Misread the right page | 5 |
| Abstained although the page has the figures | 2 |
<!-- lost:end -->

<!-- errors:start -->
| Gold page given, cause of the failure | Cases |
| --- | ---: |
| Error in the question or in the reference answer | 10 |
| Wrong row, column or period, or a figure left out | 5 |
| Right figures, wrong quantity or formula | 5 |
| Abstained although the page has the figures | 4 |
| Question open to another reading that the page supports | 4 |
| No final answer | 1 |
<!-- errors:end -->

<!-- operand-check:start -->
The operand check of the interface is a weak signal of these errors: in the three-page condition it flagged 1 of the 41 answers with a wrong figure.
<!-- operand-check:end -->

## Limitations

- **The assistant can state wrong figures.** The prompt asks for figures from the excerpts only, but nothing enforces it. After each answer the interface lists operands of the calculations that are not printed in the retrieved pages. This check does not detect a printed figure taken from the wrong row, year or company, so it finds few of the wrong answers.
- **Questions that do not name a company are ambiguous.** The assistant may answer from the page of another filing that fits the question equally well.
- **The corpus is FinQA, not full filings.** Each document is one page of an annual report, and its running text is lower-cased by the dataset.
- **Each question is independent.** Earlier messages of the conversation are not sent to the model.
- **One model and one run per question were evaluated.** The answer sample is small, so differences of a few points between conditions are not meaningful.
- **Live quotes were tested with stubbed responses only.** No Finnhub key was available for this version.

## Network use

Questions, filings and answers stay on the machine when Ollama runs locally. These requests leave it: the FinQA download, the embedding model from the Hugging Face Hub (set `HF_HUB_OFFLINE=1` after the first run to stop later checks), the ticker symbol sent to Finnhub when the quote tool is used with a key, and a KaTeX style sheet that the Chainlit page loads from jsDelivr.

## Development

```bash
uv run ruff format --check . && uv run ruff check .
uv run mypy
uv run pytest       # no network, dataset or model needed
```

## Data and licence

The code is released under the [MIT License](LICENSE).

The data is not stored in this repository, except for the test and dev questions quoted in `results`. FinQA is distributed by its authors under the MIT License, Copyright (c) 2021 Zhiyu Chen:

> Zhiyu Chen, Wenhu Chen, Charese Smiley, Sameena Shah, Iana Borova, Dylan Langdon, Reema Moussa, Matt Beane, Ting-Hao Huang, Bryan Routledge and William Yang Wang. [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://arxiv.org/abs/2109.00122). EMNLP 2021.

`qwen3.5:9b`, `BAAI/bge-small-en-v1.5` and `all-mpnet-base-v2` are downloaded from their publishers under their own licences.
