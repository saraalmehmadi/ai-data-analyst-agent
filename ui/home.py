"""Start screen shown before a dataset is loaded."""

import streamlit as st

from .state import load_sample
from .theme import ILLUSTRATION, icon, icon_tile

FEATURES = [
    ("chat", "indigo", "Ask in plain language",
     "Questions in English or Arabic, including follow-ups like “now as a pie chart”."),
    ("shield", "teal", "Numbers you can trust",
     "Every figure is calculated by tested Python tools and checked before it is shown."),
    ("bars", "amber", "Explore and visualize",
     "Data quality, statistics, filters, and interactive charts in one workspace."),
]


def render_home() -> None:
    with st.container(key="welcome"):
        left, right = st.columns([3, 2], vertical_alignment="center")
        with left:
            st.markdown(
                f'<span class="eyebrow">{icon("sparkle", 13)} AI data workspace</span>'
                '<div class="welcome-title">Understand your data in minutes</div>'
                '<div class="welcome-text">Upload a CSV or Excel file, check its quality, and ask '
                "questions. Answers come with tables and charts.</div>",
                unsafe_allow_html=True,
            )
            st.write("")
            st.button("Open the sample dataset", type="primary", icon=":material/arrow_forward:",
                      icon_position="right", on_click=load_sample, key="home_sample")
        right.markdown(f'<div style="text-align:center">{ILLUSTRATION}</div>', unsafe_allow_html=True)

    cards = "".join(
        f'<div class="feature">{icon_tile(name, tone)}<h4>{title}</h4><p>{text}</p></div>'
        for name, tone, title, text in FEATURES
    )
    st.markdown(f'<div class="features">{cards}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="muted" style="margin-top:1rem">{icon("upload", 14)}&nbsp; Supports .csv and '
        ".xlsx files up to 200 MB. Use the upload area in the sidebar.</p>",
        unsafe_allow_html=True,
    )
