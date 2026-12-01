"""Chart downloads: PNG (for reports and slides) and interactive HTML.

PNG export uses Plotly's own browser-side image export (Plotly.downloadImage), so no
extra Python packages or headless browsers are needed. Both downloads use the same
styled figure that is displayed.
"""

from __future__ import annotations

import json
import re

import plotly.graph_objects as go
import streamlit as st
from plotly.offline import get_plotlyjs_version

PLOTLY_JS = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"
PNG_WIDTH = 1200


def chart_filename(title: str | None, default: str = "chart") -> str:
    """'Total Sales by Region · Region = West' -> 'total-sales-by-region-region-west'.
    Arabic letters are kept."""
    text = re.sub(r"<[^>]+>", " ", title or "")
    text = re.sub(r"[^\w\s-]", " ", text)
    text = re.sub(r"[\s_]+", "-", text).strip("-").lower()[:80].strip("-")
    return text or default


def png_export_html(fig: go.Figure, filename: str) -> str:
    """A small button that renders the figure off-screen and downloads it as PNG."""
    # Every "<", ">" and "&" is escaped, so text from the data (titles, labels) can never
    # close the <script> block or open new markup. The JSON stays valid.
    spec = _script_safe(fig.to_json())
    name = _script_safe(json.dumps(filename))
    height = int(fig.layout.height or 500)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<script src="{PLOTLY_JS}"></script>
<style>
  body {{ margin: 0; font-family: "IBM Plex Sans Arabic", system-ui, sans-serif; }}
  button {{ display: inline-flex; align-items: center; gap: .45rem; width: 100%;
    justify-content: center; border: 0; border-radius: 8px; padding: .5rem .9rem;
    background: #6655CC; color: #fff; font: 600 14px inherit; cursor: pointer;
    font-family: inherit; transition: background .15s ease; }}
  button:hover {{ background: #5544BF; }}
  button:disabled {{ opacity: .6; cursor: wait; }}
</style></head><body>
<button id="png" type="button">
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
       stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M12 4v11M7 10l5 5 5-5"/><path d="M4 18v1a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-1"/></svg>
  PNG image
</button>
<script>
  const fig = {spec};
  const button = document.getElementById("png");
  button.addEventListener("click", async () => {{
    button.disabled = true;
    // Render the same figure into a hidden element, export it, then clean up.
    const holder = document.createElement("div");
    holder.style.cssText = "position:absolute;left:-10000px;top:0;width:{PNG_WIDTH}px;height:{height}px";
    document.body.appendChild(holder);
    try {{
      const layout = Object.assign({{}}, fig.layout, {{width: {PNG_WIDTH}, height: {height}}});
      await Plotly.newPlot(holder, fig.data, layout, {{staticPlot: true}});
      await Plotly.downloadImage(holder, {{format: "png", filename: {name},
                                          width: {PNG_WIDTH}, height: {height}, scale: 2}});
    }} finally {{
      Plotly.purge(holder);
      holder.remove();
      button.disabled = false;
    }}
  }});
</script></body></html>"""


def chart_download_menu(fig: go.Figure, key: str, label: str = "Download chart") -> None:
    """'Download chart' menu with PNG (primary) and interactive HTML."""
    filename = chart_filename(fig.layout.title.text)
    with st.popover(label, icon=":material/download:", type="tertiary"):
        st.caption("PNG for reports and presentations")
        st.iframe(png_export_html(fig, filename), height=44)
        st.download_button(
            "Interactive HTML", fig.to_html(include_plotlyjs="cdn", full_html=True),
            file_name=f"{filename}.html", mime="text/html", icon=":material/code:",
            key=f"html_{key}", width="stretch",
        )


def _script_safe(json_text: str) -> str:
    return (json_text.replace("<", r"\u003c").replace(">", r"\u003e")
            .replace("&", r"\u0026"))
