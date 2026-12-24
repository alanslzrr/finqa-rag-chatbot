# FinQA filings assistant

Ask about the annual report pages in the FinQA corpus: 2,789 pages from 137 US public companies, filing years 1999 to 2019.

- **Name the company and the year.** Many pages report the same item, and a question that does not say whose figure it wants cannot be resolved. The settings panel can limit the search to one ticker and one annual report.
- **Open the sources.** Each answer links the pages the model received. The answer can be wrong even when the right page was found.
- **Live quotes** need a Finnhub key in the server configuration. Without it, the assistant says that quotes are disabled.

Each question is answered on its own; earlier messages are not sent to the model.
