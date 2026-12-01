# AI Data Analyst Agent

An AI-powered data analysis workspace. Upload a CSV or Excel file and ask questions in **English or Arabic**. You get accurate answers with tables, KPI cards, and interactive charts.

**Objective:** make data analysis conversational without sacrificing accuracy. Google Gemini interprets the question and decides which analysis to run. **Every number is calculated by tested Python code (pandas), never by the AI.**

![Home page](docs/screenshots/HomePage.png)

## Key features

- **Conversational analysis** in English, Arabic (including Saudi dialect), and mixed Arabic-English, with support for typos and follow-up questions.
- **Analytical outputs:**
  - totals, averages, counts, distinct counts, rankings, filters, and time trends;
  - several measures at once (e.g. total sales and profit by region).
- **Interactive charts:** bar, grouped bar, line, scatter, histogram, box, and pie, downloadable as PNG or interactive HTML.
- **Data quality and structure checks:** missing values, duplicates, outliers, unnamed headers, and total rows.
- **CSV and Excel support,** with worksheet selection and a session dataset library.
- **Reliability safeguards:** validated tool calls, number verification against calculated results, and automatically generated chart titles.
- **Optional local chat history** that reconnects each conversation to its original dataset.

## Screenshots

| AI Assistant | Arabic conversation |
|---|---|
| ![AI Assistant](docs/screenshots/AiConvo.png) | ![Arabic conversation](docs/screenshots/Arabic.png) |

| Dataset overview | Data quality |
|---|---|
| ![Dataset overview](docs/screenshots/Overview.png) | ![Data quality](docs/screenshots/DataQuality.png) |

## How it works

The app uses **Gemini function calling**:

1. Gemini receives the question and a short summary of the columns. The full file is never sent.
2. Gemini chooses from a fixed set of registered analysis tools, such as `group_and_aggregate`, `calculate_metric`, and `create_chart`, and supplies the arguments.
3. The app validates each call and runs the tool with **pandas** on the dataset.
4. Gemini explains the results. The app checks every number in the answer against the calculated values.

No AI-generated code is ever executed. See [docs/TECHNICAL.md](docs/TECHNICAL.md) for the full architecture.

## Technology stack

Python 3.12 · Streamlit · pandas · NumPy · Plotly · openpyxl · Google Gemini (`google-genai`) · SQLite

## Getting started

**Requirements:** Python 3.12 and a [Google Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone <your-repository-url>
cd Ai-Agent-Data-Analyst

python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your key:

```
GEMINI_API_KEY=your-api-key-here
```

Launch the app:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501, then upload a file or click **Use sample dataset**.

## Documentation

[docs/TECHNICAL.md](docs/TECHNICAL.md) covers:
- architecture and the function-calling flow;
- the analysis engine;
- configuration options;
- testing;
- privacy and security;
- known limitations.
