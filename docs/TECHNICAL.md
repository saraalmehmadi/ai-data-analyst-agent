# Technical documentation

This document covers the architecture, implementation, configuration, testing, privacy and security, and known limitations of the AI Data Analyst Agent. For an overview and quick start, see the [README](../README.md).

## Contents

- [Architecture](#architecture)
- [Gemini function calling](#gemini-function-calling)
- [Analysis engine](#analysis-engine)
- [Interface](#interface)
- [Datasets, chat history, and memory](#datasets-chat-history-and-memory)
- [Configuration](#configuration)
- [Testing](#testing)
- [Privacy and security](#privacy-and-security)
- [Known limitations](#known-limitations)

## Architecture

```mermaid
flowchart LR
    U[User] -->|question| UI[Streamlit UI<br/>app.py, ui/]
    UI -->|question + column summary| AG[Agent loop<br/>agent/gemini_agent.py]
    AG <-->|function calling| G[(Google Gemini)]
    AG -->|validated tool call| REG[Tool registry<br/>agent/tool_registry.py]
    REG -->|pandas| TL[Analysis tools<br/>tools/]
    TL -->|numbers, tables, charts| REG
    REG -->|bounded JSON results| AG
    AG -->|answer + grounding check| UI
    UI <-->|optional| DB[(Local storage<br/>storage/)]
```

| Folder | Responsibility |
|---|---|
| [`tools/`](../tools/) | Deterministic analysis: loading (CSV/XLSX), structure and quality checks, statistics, aggregation, filtering, charts. No AI. |
| [`agent/`](../agent/) | Gemini loop, tool registry and argument validation, prompts, memory, labels and titles, grounding checks. |
| [`ui/`](../ui/) | Streamlit views, chat, dataset library, chat history, downloads, theme. Layout only, no calculations. |
| [`storage/`](../storage/) | SQLite chat history store and the optional local dataset store. |
| [`tests/`](../tests/) | Unit, regression, UI (Streamlit `AppTest`), mocked-agent, and opt-in live tests. |

## Gemini function calling

1. The app sends Gemini the question, a **bounded column summary** (names, types, roles, a few example values, counts, structure warnings), and the declarations of **11 registered tools**: `get_dataset_overview`, `check_data_quality`, `get_column_profile`, `find_matching_values`, `calculate_metric`, `group_and_aggregate`, `aggregate_over_time`, `show_rows`, `describe_numeric_columns`, `correlate_columns`, and `create_chart`.
2. Gemini replies with one or more **function calls** (a tool name plus JSON arguments).
3. The app **validates** every call:
   - the tool must be registered;
   - the arguments must be known and correctly typed;
   - the columns, values, and filters must exist.

   Misspelled values get "closest match" suggestions.
4. The tool runs on the dataset with pandas. The original DataFrame is never modified.
5. Bounded results go back to Gemini: at most 30 rows, and text values shortened to 200 characters. Gemini may call more tools, up to 6 rounds and 5 calls per round.
6. Gemini writes the explanation. The app then:
   - **checks every number** in the answer against the tool results (unmatched numbers are shown as unverified);
   - shows the tables, KPI cards, and charts under the answer.

Filters are structured data, e.g. `{"column": "Region", "operator": "==", "value": "West"}`. `eval`, `exec`, and `DataFrame.query` are never used.

**Answer language.** It's detected from the sentence structure of the latest question. Arabic question and function words, Saudi-dialect commands, and Arabic-led sentences get an Arabic answer, even when they contain English column names ("خليها line chart"). English questions get English answers.

**Chart titles and labels.** They're generated from the validated chart configuration (e.g. "Total Sales and Total Profit by Region", or "إجمالي Sales حسب Region"), never from free AI text. A short caution is added when a chart type can mislead, for example a line across unordered categories.

## Analysis engine

- **Loading:** CSV (with encoding fallbacks) and `.xlsx` (via openpyxl, with a worksheet picker). The file type is detected from the content.
  - Dates are detected only from explicit formats; ambiguous day/month columns stay as text.
  - Codes with leading zeros (`01234`) are kept as text.
- **Structure checks:** unnamed or numeric-looking headers, empty rows, total and subtotal rows (English and Arabic), and sparse report- or dashboard-style layouts. These only produce warnings; the data is never changed.
- **Quality:** missing values, duplicate rows, empty and constant columns, and IQR outliers.
- **Statistics:** numeric summaries, frequency tables, and correlations (Pearson, Spearman, Kendall). Likely identifier columns are left out of defaults.
- **Aggregation:**
  - group-by with one or several measures (e.g. total sales *and* total profit per region);
  - time periods (day, week, month, quarter, year);
  - whole-dataset metrics.

  Missing data is reported as missing, never as zero.
- **Charts:** bar (including grouped bars for several measures), line, scatter, histogram, box, and pie, using a colorblind-checked palette.
  - **PNG download** uses Plotly's browser-side export.
  - **HTML download** is an interactive file.

## Interface

The sidebar has five parts; every section except New chat can be collapsed.

| Section | What it does |
|---|---|
| **New chat** | Starts a new conversation on the active dataset. |
| **Workspace** | AI Assistant (default), Overview, Data, Data quality, Statistics, Filter, Charts. |
| **My datasets** | Upload and switch between CSV/XLSX files. The active dataset is labelled "Active". Each dataset's "⋯" menu can close it, remove it, or save or delete a local copy. |
| **Recent chats** | Saved conversations, each with a "⋯" menu (rename, delete). |
| **Settings & privacy** | Switches for saving chats and datasets, plus a short privacy summary. |

**Chat features:**
- a context bar shows the active dataset and worksheet;
- the conversation area scrolls to the newest answer;
- KPI cards sit side by side;
- Copy and Download chart sit next to each other;
- failed answers have a Retry button;
- short notifications confirm uploads, renames, and saves.

Arabic answers are laid out right-to-left.

## Datasets, chat history, and memory

**Dataset library**
- **Identity:** every uploaded file stays available for the session and is identified by the SHA-256 of its content, so duplicates are never listed.
- **Workbooks:** each Excel workbook remembers its worksheet.
- **Switching:** changing the dataset or worksheet starts a fresh analysis, so context never moves between them.
- **Limits:** at most 8 files and 300 MB of file data in memory; the oldest are replaced first.
- **Optional saving:** datasets can be saved on this computer. This is **off by default** and turned on in *Settings & privacy*.
  - Files go to `.local_datasets/`, named by hash.
  - Each one is re-verified against its hash before use.
  - Copies can be deleted one by one or all at once.

**Conversation memory**
- **What's kept:** the last 6 question/answer pairs and the last analysis (tool, measures, grouping, filters, chart). It's used for follow-ups such as "and the South?" or "make it a pie chart". Every answer is recalculated with the tools.
- **Independent questions** don't inherit earlier filters, grouping, or measures.

**Chat history** (SQLite, `.chat_history/history.db`)
- **Fingerprint:** each conversation is tied to a fingerprint, the SHA-256 of the file content plus the worksheet.
- **Reopening:** if the matching dataset is available, it is reconnected automatically, and tables and charts are recalculated from the saved tool calls.
- **Missing dataset:** the conversation opens read-only, naming the required file, with a **Reconnect dataset** upload.
- **New chat** keeps the previous conversation; **Clear chat** erases the current one; **Delete** removes a saved one.
- **Stored:** titles, questions, answers, tool settings (column names, filter values), analysis context, and the fingerprint.
- **Never stored:** file contents, table data, chart data, and API keys.

## Configuration

Copy [`.env.example`](../.env.example) to `.env`.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | For the AI Assistant | none | Google Gemini API key |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Gemini model name |
| `LOCAL_CHAT_HISTORY` | No | `auto` | Chat history: `auto` (localhost only), `on`, or `off` |
| `CHAT_HISTORY_DB` | No | `.chat_history/history.db` | Chat history database |
| `LOCAL_DATASET_STORAGE` | No | `auto` | Whether datasets *may* be saved locally (saving must still be switched on in the app) |
| `LOCAL_DATASET_DIR` | No | `.local_datasets` | Folder for saved datasets |

Without an API key, every view except the AI Assistant still works.

## Testing

All tests use Python's built-in `unittest`. Gemini responses are **mocked** by default, so the suite is deterministic and needs no API key or network access.

```bash
python -m unittest discover -s tests -t . -v
```

Live Gemini tests make real API calls and use quota. They're skipped unless enabled:

```powershell
$env:RUN_LIVE_TESTS="1"; python -m unittest tests.test_agent_live -v
```

| Suite | Last verified result |
|---|---|
| Offline (unit, regression, UI, mocked agent) | 232 run: 222 passed, 0 failed, 10 skipped (the live tests) |
| Live Gemini (10 tests) | All have passed against the real API, re-run selectively to save quota |

Free-tier rate limits (HTTP 429) can make live tests fail temporarily. The app shows a friendly "try again" message in that case.

## Privacy and security

- **Sent to Google Gemini:** the question, a bounded column summary (names, types, a few example values), and bounded tool results. Full files are never sent.
- **Untrusted data:** dataset text is treated as data, never as instructions. Only registered tools with validated arguments can run, and no AI-generated code is executed.
- **API key:** read from `.env`, never displayed or logged.
- **Error messages** shown to users contain no stack traces, prompts, or raw API errors.
- **Datasets** stay in memory for the session. They are written to disk only if dataset saving is switched on.
- **Local storage availability:** chat history and dataset saving are allowed only when the app is opened via `localhost`, because shared deployments have no user isolation.
- **Git:** `.env`, `.venv/`, `.chat_history/`, `.local_datasets/`, `*.db`, caches, logs, and any data files other than `data/sample_sales.csv` are git-ignored. A test verifies this.

## Known limitations

- **Gemini decides interpretation:** whether a question is a follow-up, and how it maps to columns, is up to the model. The number check is a safety net, not a guarantee.
- **The number check skips values below 10.**
- **Several measures share one axis:** measures of very different scale are better shown in separate charts.
- **Excel limits:** only `.xlsx` is supported, and formulas are read as their last saved values.
- **Report files are flagged, not restructured:** report and dashboard layouts get warnings only.
- **PNG export needs internet:** it loads Plotly.js from its CDN.
- **Local storage is single-user:** it has no accounts and is unencrypted.
- **The dataset library lives in the session:** without dataset saving, reloading the page clears My Datasets.
- **The Chart builder plots one measure at a time:** grouped multi-measure charts are available through the AI Assistant.
- **Styling depends on Streamlit internals:** parts of the look rely on Streamlit's page structure and may need adjustment after a Streamlit upgrade.
