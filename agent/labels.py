"""Readable, deterministic labels and titles for metrics, tables, and charts.

Titles are built from the validated tool arguments (never from free AI text), so a
chart title always names exactly the measures that were plotted. Column names and
values are kept as they appear in the data; only the connecting words are translated.
"""

from __future__ import annotations

_AGG = {
    "English": {"sum": "Total", "mean": "Average", "median": "Median", "min": "Minimum",
                "max": "Maximum", "count": "Count of", "nunique": "Distinct",
                "std": "Std. dev. of"},
    "Arabic": {"sum": "إجمالي", "mean": "متوسط", "median": "وسيط", "min": "أدنى",
               "max": "أعلى", "count": "عدد", "nunique": "عدد القيم المختلفة لـ",
               "std": "الانحراف المعياري لـ"},
}
_WORDS = {
    "English": {"rows": "Number of rows", "and": " and ", "by": "by", "per": "per",
                "vs": "vs", "distribution": "Distribution of", "summary": "Summary statistics",
                "correlations": "Strongest correlations", "of": "of", "matching": "matching rows"},
    "Arabic": {"rows": "عدد السجلات", "and": " و", "by": "حسب", "per": "لكل",
               "vs": "مقابل", "distribution": "توزيع", "summary": "ملخص إحصائي",
               "correlations": "أقوى الارتباطات", "of": "من", "matching": "صف مطابق"},
}
_FREQ = {
    "English": {"day": "day", "week": "week", "month": "month", "quarter": "quarter", "year": "year"},
    "Arabic": {"day": "يوم", "week": "أسبوع", "month": "شهر", "quarter": "ربع سنة", "year": "سنة"},
}
_OPS = {"==": "=", "!=": "≠", ">": ">", ">=": "≥", "<": "<", "<=": "≤"}


def _lang(language: str) -> str:
    return "Arabic" if language == "Arabic" else "English"


def word(key: str, language: str = "English") -> str:
    return _WORDS[_lang(language)][key]


def measure_label(column: str | None, aggregation: str, language: str = "English") -> str:
    """'Total Sales', 'Average Profit', 'إجمالي Sales'; 'Number of rows' without a column."""
    lang = _lang(language)
    if column is None:
        return _WORDS[lang]["rows"]
    return f"{_AGG[lang].get(aggregation, aggregation)} {column}"


def join_labels(labels: list[str], language: str = "English") -> str:
    return word("and", language).join(labels)


def filter_suffix(filters, language: str = "English") -> str:
    """' · Region = West' for up to two filters (+N more)."""
    if not filters or not isinstance(filters, list):
        return ""
    parts = []
    for f in filters[:2]:
        if not isinstance(f, dict):
            continue
        column, op, value = f.get("column"), f.get("operator"), f.get("value")
        if op in _OPS:
            parts.append(f"{column} {_OPS[op]} {value}")
        elif op in ("in", "not_in") and isinstance(value, list):
            sign = "∈" if op == "in" else "∉"
            parts.append(f"{column} {sign} {', '.join(map(str, value[:3]))}")
        elif op == "between" and isinstance(value, list) and len(value) == 2:
            parts.append(f"{column} {value[0]}–{value[1]}")
        elif op == "contains":
            parts.append(f"{column} ∋ “{value}”")
        elif op in ("is_null", "not_null"):
            parts.append(f"{column} {'∅' if op == 'is_null' else '≠ ∅'}")
    if not parts:
        return ""
    extra = f" +{len(filters) - 2}" if len(filters) > 2 else ""
    return " · " + "; ".join(parts) + extra


def grouped_title(labels: list[str], group_by: list[str], language: str = "English") -> str:
    return f"{join_labels(labels, language)} {word('by', language)} {', '.join(group_by)}"


def period_title(labels: list[str], frequency: str, language: str = "English") -> str:
    lang = _lang(language)
    return f"{join_labels(labels, language)} {word('per', language)} {_FREQ[lang][frequency]}"


def chart_title(chart_type: str, x: str, ys: list[str] | None, aggregations: list[str],
                language: str = "English", frequency: str | None = None,
                filters=None) -> str:
    """Title that describes exactly what the chart shows."""
    if chart_type == "histogram":
        title = f"{word('distribution', language)} {x}"
    elif chart_type == "box":
        split = ys[0] if ys else None
        title = f"{word('distribution', language)} {x}"
        if split:
            title += f" {word('by', language)} {split}"
    elif chart_type == "scatter":
        title = f"{ys[0]} {word('vs', language)} {x}"
    else:
        labels = ([measure_label(y, a, language) for y, a in zip(ys, aggregations)]
                  if ys else [measure_label(None, "count", language)])
        title = (period_title(labels, frequency, language) if frequency
                 else grouped_title(labels, [x], language))
    return title + filter_suffix(filters, language)
