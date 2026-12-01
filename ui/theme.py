"""Visual identity: a small CSS layer on top of .streamlit/config.toml, inline SVG icons
for custom HTML, and chart styling.

Design: off-white canvas, white surfaces with soft shadows, one indigo accent and a
few tinted icon tiles. Motion is short, one-shot, and disabled for reduced motion.
"""

import html

import plotly.graph_objects as go
import streamlit as st

PRIMARY = "#6655CC"
ACCENT = "#E8E5F8"
TEXT = "#252531"
MUTED = "#6B6B80"
BORDER = "#E7E6F0"
CANVAS = "#FAFAFD"

# Diverging scale for correlations: orange (negative) -> neutral -> indigo (positive).
DIVERGING = [[0.0, "#eb6834"], [0.5, "#F3F3F6"], [1.0, PRIMARY]]

# Tinted backgrounds for icon tiles: (background, foreground)
TONES = {
    "indigo": ("#EEEBFB", "#5B4BC4"),
    "teal": ("#E3F5EF", "#127A58"),
    "amber": ("#FDF1DC", "#A2620A"),
    "rose": ("#FCE9EF", "#B53A64"),
    "sky": ("#E5F0FB", "#1F65B0"),
}

# Minimal 24px outline icons (stroke = currentColor) for custom HTML.
_ICONS = {
    "chat": '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" '
            'height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/>'
            '<rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "table": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M3 15h18M9 4v16"/>',
    "shield": '<path d="M12 3l7 3v6c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6z"/><path d="M9 12l2 2 4-4"/>',
    "sigma": '<path d="M18 5H6l6 7-6 7h12"/>',
    "funnel": '<path d="M4 5h16l-6 7.5V19l-4-2v-4.5z"/>',
    "bars": '<path d="M4 20h16"/><rect x="6" y="11" width="3" height="7" rx="1"/>'
            '<rect x="11" y="6" width="3" height="12" rx="1"/><rect x="16" y="13" width="3" height="5" rx="1"/>',
    "upload": '<path d="M12 15V4M7 9l5-5 5 5"/><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
    "sparkle": '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/>'
               '<path d="M19 16l.6 1.6 1.6.6-1.6.6L19 20.4l-.6-1.6-1.6-.6 1.6-.6z"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 '
             '6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9S9.5 5.6 12 3z"/>',
}


def icon(name: str, size: int = 18) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{_ICONS[name]}</svg>')


def icon_tile(name: str, tone: str = "indigo", size: int = 36) -> str:
    bg, fg = TONES[tone]
    return (f'<span class="icon-tile" style="width:{size}px;height:{size}px;background:{bg};'
            f'color:{fg}">{icon(name, int(size * 0.5))}</span>')


LOGO = (
    '<svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true">'
    '<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#7C6CE4"/><stop offset="1" stop-color="#5544BF"/>'
    '</linearGradient></defs>'
    '<rect width="32" height="32" rx="9" fill="url(#lg)"/>'
    '<rect x="8" y="16" width="3.6" height="8" rx="1.4" fill="#fff" opacity=".75"/>'
    '<rect x="14.2" y="11" width="3.6" height="13" rx="1.4" fill="#fff"/>'
    '<rect x="20.4" y="14" width="3.6" height="10" rx="1.4" fill="#fff" opacity=".75"/>'
    '<circle cx="23.5" cy="8.5" r="2.2" fill="#C9C1F7"/></svg>'
)

ILLUSTRATION = (
    '<svg viewBox="0 0 220 150" width="100%" style="max-width:250px" aria-hidden="true">'
    '<rect x="10" y="14" width="200" height="122" rx="14" fill="#fff" stroke="#E7E6F0"/>'
    '<rect x="26" y="30" width="60" height="8" rx="4" fill="#E8E5F8"/>'
    '<rect x="26" y="44" width="38" height="6" rx="3" fill="#F0EFF6"/>'
    '<rect x="30" y="92" width="16" height="28" rx="4" fill="#D9D3F6"/>'
    '<rect x="54" y="76" width="16" height="44" rx="4" fill="#B3A8EE"/>'
    '<rect x="78" y="62" width="16" height="58" rx="4" fill="#6655CC"/>'
    '<rect x="102" y="84" width="16" height="36" rx="4" fill="#C7BFF2"/>'
    '<path d="M132 104 L150 88 L168 94 L190 66" fill="none" stroke="#1baf7a" stroke-width="3" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="190" cy="66" r="4.5" fill="#fff" stroke="#1baf7a" stroke-width="3"/>'
    '<rect x="132" y="30" width="62" height="22" rx="11" fill="#EEEBFB"/>'
    '<path d="M144 41l3 3 6-6" fill="none" stroke="#6655CC" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '<rect x="158" y="38" width="26" height="6" rx="3" fill="#B3A8EE"/></svg>'
)

_CSS = f"""
<style>
@keyframes fadeUp {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes dot {{ 0%, 80%, 100% {{ opacity: .25; transform: scale(.8); }} 40% {{ opacity: 1; transform: scale(1); }} }}

/* Hide Streamlit branding and deploy controls; keep the sidebar toggle working. */
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"],
footer {{ display: none !important; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* Extra bottom space so the pinned chat input never covers charts or their buttons. */
.block-container {{ padding-top: 2rem; padding-bottom: 9rem; max-width: 1100px;
    animation: fadeUp .3s ease-out; }}
h1, h2, h3, h4 {{ letter-spacing: -0.015em; color: {TEXT}; }}
.muted {{ color: {MUTED}; font-size: .88rem; }}
.icon-tile {{ display: inline-flex; align-items: center; justify-content: center;
    border-radius: 10px; flex: none; }}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
[data-testid="stSidebarContent"] {{ padding-top: .4rem; }}
.brand {{ display: flex; align-items: center; gap: .6rem; margin: 0 0 1rem .1rem; }}
.brand b {{ font-size: 1rem; font-weight: 650; color: {TEXT}; letter-spacing: -0.01em; }}
.brand .tag {{ font-size: .62rem; font-weight: 700; letter-spacing: .05em; color: {PRIMARY};
    background: {ACCENT}; border-radius: 5px; padding: .1rem .35rem; margin-left: .15rem; }}
.side-label {{ font-size: .68rem; font-weight: 600; letter-spacing: .07em; text-transform: uppercase;
    color: #8A8A9C; margin: .75rem 0 .25rem .2rem; }}
[data-testid="stSidebarContent"] [data-testid="stVerticalBlock"] {{ gap: .45rem; }}
.st-key-new_chat button {{ min-height: 2.3rem; font-weight: 600; }}

/* My datasets */
[class*="st-key-dataset_item_"] {{ gap: 0 !important; }}
[class*="st-key-ds_"] button {{ justify-content: flex-start; text-align: left; font-size: .85rem;
    padding: .25rem .5rem; min-height: 1.9rem; border: 1px solid transparent; }}
[class*="st-key-ds_"] button p {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
[class*="st-key-ds_"] button[data-testid="stBaseButton-primary"] {{
    background: #fff; color: {PRIMARY}; border-color: {BORDER}; box-shadow: 0 1px 3px rgba(37,37,49,.06); }}
.ds-meta {{ color: {MUTED}; font-size: .72rem; margin: -.2rem 0 .1rem 2.1rem; overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap; }}
.privacy-list {{ color: {MUTED}; font-size: .78rem; line-height: 1.55; margin-top: .4rem; }}

[class*="st-key-nav_"] {{ margin-bottom: -0.6rem; }}
[class*="st-key-nav_"] button {{
    justify-content: flex-start; border: 1px solid transparent; background: transparent;
    color: #4A4A60; padding: .32rem .65rem; min-height: 2.1rem; font-weight: 500;
    transition: background .15s ease, color .15s ease;
}}
[class*="st-key-nav_"] button:hover {{ background: #ECEBF5; color: {TEXT}; }}
[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] {{
    background: #fff; color: {PRIMARY}; font-weight: 600; border-color: {BORDER};
    box-shadow: 0 1px 3px rgba(37, 37, 49, .07);
}}

.st-key-dataset_card {{ background: #fff; border: 1px solid {BORDER}; border-radius: 12px;
    padding: .65rem .75rem .35rem; gap: .25rem; box-shadow: 0 1px 3px rgba(37, 37, 49, .05); }}
.dataset-row {{ display: flex; gap: .6rem; align-items: center; min-width: 0; }}
.dataset-row > div {{ min-width: 0; }}
.dataset-name {{ font-weight: 600; font-size: .88rem; overflow: hidden; text-overflow: ellipsis;
    white-space: nowrap; color: {TEXT}; }}
.dataset-meta {{ color: {MUTED}; font-size: .76rem; }}

/* ---------- Upload area ---------- */
[data-testid="stFileUploaderDropzone"] {{
    background: #FBFAFF; border: 1.5px dashed #CEC6F2; border-radius: 12px; padding: .8rem;
    transition: border-color .15s ease, background .15s ease;
}}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: {PRIMARY}; background: #F5F3FE; }}
[data-testid="stFileUploaderDropzone"] svg {{ color: {PRIMARY}; }}

/* ---------- Surfaces ---------- */
[data-testid="stMetric"] {{ background: #fff; border: 1px solid {BORDER}; border-radius: 12px;
    padding: .8rem 1rem; box-shadow: 0 1px 3px rgba(37, 37, 49, .05);
    transition: box-shadow .2s ease, transform .2s ease; }}
[data-testid="stMetric"]:hover {{ box-shadow: 0 6px 16px rgba(102, 85, 204, .10); transform: translateY(-1px); }}
[data-testid="stMetricLabel"] p {{ font-size: .8rem; color: {MUTED}; font-weight: 500; }}
[data-testid="stMetricValue"] {{ font-size: 1.5rem; font-weight: 650; color: {TEXT}; }}
[data-testid="stDataFrame"] {{ border-radius: 10px; }}
[class*="st-key-card_"] {{ background: #fff; box-shadow: 0 1px 3px rgba(37, 37, 49, .05); }}

/* ---------- Page header ---------- */
.page-header {{ display: flex; align-items: center; gap: .75rem; margin-bottom: 1.2rem; }}
.page-header h2 {{ font-size: 1.3rem; margin: 0; padding: 0; line-height: 1.2; }}
.page-header span.sub {{ display: block; color: {MUTED}; font-size: .84rem; margin-top: .1rem; }}

/* ---------- Welcome sections ---------- */
.st-key-welcome, .st-key-chat_welcome {{
    background: linear-gradient(135deg, #F4F2FE 0%, #FFFFFF 55%);
    border: 1px solid {BORDER}; border-radius: 16px; padding: 1.6rem 1.8rem;
    box-shadow: 0 1px 3px rgba(37, 37, 49, .04);
}}
.eyebrow {{ display: inline-flex; align-items: center; gap: .35rem; font-size: .74rem;
    font-weight: 600; color: {PRIMARY}; background: #fff; border: 1px solid #E2DDF8;
    border-radius: 999px; padding: .2rem .65rem; }}
.welcome-title {{ font-size: 1.7rem; font-weight: 650; letter-spacing: -0.02em; margin: .7rem 0 .35rem;
    color: {TEXT}; line-height: 1.2; }}
.welcome-text {{ color: {MUTED}; font-size: .96rem; line-height: 1.6; max-width: 34rem; }}
.features {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: .9rem;
    margin-top: 1.1rem; }}
.feature {{ background: #fff; border: 1px solid {BORDER}; border-radius: 14px; padding: 1rem 1.05rem;
    box-shadow: 0 1px 3px rgba(37, 37, 49, .04); transition: box-shadow .2s ease, transform .2s ease; }}
.feature:hover {{ box-shadow: 0 8px 20px rgba(102, 85, 204, .10); transform: translateY(-2px); }}
.feature h4 {{ font-size: .95rem; margin: .7rem 0 .2rem; padding: 0; }}
.feature p {{ color: {MUTED}; font-size: .85rem; margin: 0; line-height: 1.5; }}
.chat-welcome {{ display: flex; gap: .9rem; align-items: flex-start; }}
.chat-welcome h3 {{ font-size: 1.1rem; margin: 0 0 .2rem; padding: 0; }}
.chat-welcome p {{ color: {MUTED}; font-size: .9rem; margin: 0; }}

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {{ background: #fff; border: 1px solid {BORDER}; border-radius: 14px;
    padding: .85rem 1rem; gap: .75rem; box-shadow: 0 1px 3px rgba(37, 37, 49, .04);
    animation: fadeUp .25s ease-out; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
    flex-direction: row-reverse; background: #EEEBFB; border-color: transparent; box-shadow: none;
    border-radius: 14px 14px 4px 14px; padding: .6rem .9rem; margin-left: auto;
    width: fit-content; max-width: 78%;
}}
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {{
    width: 1.8rem; height: 1.8rem; border-radius: 9px; }}
[data-testid="stChatMessageAvatarAssistant"] {{
    background: linear-gradient(135deg, #7C6CE4, #5544BF); color: #fff; }}
[data-testid="stChatMessageAvatarUser"] {{ background: #fff; color: {PRIMARY}; }}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {{ line-height: 1.7; }}
[data-testid="stChatMessage"] strong {{ color: #3F31A8; font-weight: 650; }}
[data-testid="stChatInput"] {{ border-radius: 14px; box-shadow: 0 4px 18px rgba(37, 37, 49, .07); }}
[data-testid="stChatInput"]:focus-within {{ box-shadow: 0 0 0 3px rgba(102, 85, 204, .18); }}

.st-key-suggestions {{ margin-top: .8rem; }}
.st-key-suggestions button {{ border-radius: 999px; font-size: .84rem; padding: .3rem .85rem;
    min-height: 0; background: #fff; border: 1px solid {BORDER}; color: #45455C;
    transition: border-color .15s ease, color .15s ease, background .15s ease; }}
.st-key-suggestions button:hover {{ border-color: #BDB3EE; color: {PRIMARY}; background: #FBFAFF; }}
[class*="st-key-actions_"] button {{ color: {MUTED}; font-size: .8rem; }}
[class*="st-key-actions_"] button:hover {{ color: {PRIMARY}; }}

.privacy-note {{ text-align: center; color: {MUTED}; font-size: .76rem; margin: 1.2rem 0 .5rem; }}

/* KPI cards in answers: side by side, wrapping on narrow screens */
[class*="st-key-kpis_"] [data-testid="stMetric"] {{ min-width: 180px; }}

/* Chat history list in the sidebar */
[class*="st-key-history_row_"] {{ margin-bottom: -0.5rem; }}
[class*="st-key-conv_"] button {{ justify-content: flex-start; text-align: left; font-size: .84rem;
    padding: .25rem .5rem; min-height: 1.9rem; border: 1px solid transparent; }}
[class*="st-key-conv_"] button p {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
[class*="st-key-conv_"] button[data-testid="stBaseButton-primary"] {{
    background: #fff; color: {PRIMARY}; border-color: {BORDER}; }}

.thinking {{ display: flex; align-items: center; gap: .3rem; color: {MUTED}; font-size: .88rem; }}
.thinking i {{ width: 7px; height: 7px; border-radius: 50%; background: {PRIMARY};
    animation: dot 1.2s ease-in-out infinite; }}
.thinking i:nth-child(2) {{ animation-delay: .15s; }}
.thinking i:nth-child(3) {{ animation-delay: .3s; }}
.thinking span {{ margin-left: .4rem; }}

/* ---------- Right-to-left answers (Arabic) ---------- */
/* LTR messages: each paragraph follows its own first strong character. */
[data-testid="stChatMessage"] :is(p, li) {{ unicode-bidi: plaintext; }}
/* RTL messages: the whole block is right-to-left, so bullets and their text stay on
   the same side even when an item starts with an English word or number. English runs
   inside a line are still ordered correctly by the browser's bidi algorithm. */
[data-testid="stChatMessage"] [class*="st-key-rtl_"] [data-testid="stMarkdownContainer"] {{
    direction: rtl; text-align: right; }}
[data-testid="stChatMessage"] [class*="st-key-rtl_"] :is(p, li, ul, ol) {{
    direction: rtl; text-align: right; unicode-bidi: isolate; }}
[data-testid="stChatMessage"] [class*="st-key-rtl_"] :is(ul, ol) {{
    padding-right: 1.3rem; padding-left: 0; margin-right: 0; }}

/* ---------- Final polish: compact collapsible sidebar ---------- */
[data-testid="stSidebar"] [class*="st-key-pref_section_"] details {{
    border: none; background: transparent; box-shadow: none; }}
[data-testid="stSidebar"] [class*="st-key-pref_section_"] summary {{
    padding: .3rem .25rem; min-height: 0; border-radius: 6px; transition: background .15s ease; }}
[data-testid="stSidebar"] [class*="st-key-pref_section_"] summary:hover {{ background: #ECEBF5; }}
[data-testid="stSidebar"] [class*="st-key-pref_section_"]:not(.st-key-pref_section_settings) summary p {{
    font-size: .68rem; font-weight: 600; letter-spacing: .07em; text-transform: uppercase;
    color: #8A8A9C; }}
[data-testid="stSidebar"] [class*="st-key-pref_section_"] [data-testid="stExpanderDetails"] {{
    padding: .15rem 0 .35rem; }}
.st-key-pref_section_settings details {{ background: #fff !important; border: 1px solid {BORDER} !important;
    border-radius: 10px; }}

/* Buttons: icon and label left-aligned; long labels end with "…" (full text on hover) */
:is([class*="st-key-nav_"], [class*="st-key-ds_"], [class*="st-key-conv_"]) button > div {{
    justify-content: flex-start; width: 100%; min-width: 0; }}
:is([class*="st-key-nav_"], [class*="st-key-ds_"], [class*="st-key-conv_"]) button {{
    min-width: 0; max-width: 100%; }}
/* Rows: title takes the space, the "⋯" menu stays on the same line */
:is([class*="st-key-dataset_row_"], [class*="st-key-history_row_"]) {{ gap: .15rem !important; }}
:is([class*="st-key-dataset_row_"], [class*="st-key-history_row_"]) > *:first-child {{
    flex: 1 1 auto; min-width: 0; overflow: hidden; }}
:is([class*="st-key-dataset_row_"], [class*="st-key-history_row_"]) > *:last-child {{ flex: 0 0 auto; }}
.ds-meta.active {{ color: {PRIMARY}; font-weight: 500; }}

/* Context bar above the conversation */
.st-key-chat_toolbar {{ margin-bottom: .35rem; }}
.st-key-chat_toolbar > *:first-child {{ flex: 1 1 auto; min-width: 0; }}
.context-bar {{ display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; }}
.chip {{ display: inline-flex; align-items: center; gap: .35rem; max-width: 22rem; font-size: .8rem;
    color: #45455C; background: #fff; border: 1px solid {BORDER}; border-radius: 999px;
    padding: .18rem .65rem; transition: border-color .15s ease; }}
.chip span {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.chip svg {{ color: {PRIMARY}; flex: none; }}
.chip.strong {{ font-weight: 600; color: {TEXT}; border-color: #D9D3F6; background: #FBFAFF; }}
.chip.muted {{ color: {MUTED}; background: transparent; }}

/* Conversation area: fills the window and scrolls to the newest answer */
.st-key-chat_scroll {{ height: calc(100vh - 300px) !important; min-height: 340px; padding-right: .3rem; }}
.block-container {{ padding-bottom: 5rem; }}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str, icon_name: str, tone: str = "indigo") -> None:
    st.markdown(
        f'<div class="page-header">{icon_tile(icon_name, tone, 38)}<div><h2>{html.escape(title)}</h2>'
        f'<span class="sub">{html.escape(subtitle)}</span></div></div>',
        unsafe_allow_html=True,
    )


def thinking_html(text: str = "Analyzing your data") -> str:
    return f'<div class="thinking"><i></i><i></i><i></i><span>{html.escape(text)}...</span></div>'


def style_figure(fig: go.Figure, height: int = 420) -> go.Figure:
    """Blend a Plotly figure into the white surfaces (presentation only)."""
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="IBM Plex Sans Arabic, sans-serif", color=TEXT, size=13),
        title_font=dict(size=15),
        hoverlabel=dict(bgcolor="#fff", font_color=TEXT, bordercolor=BORDER),
        margin=dict(l=50, r=20, t=50, b=40),
    )
    fig.update_xaxes(gridcolor="#F0F0F4", linecolor=BORDER)
    fig.update_yaxes(gridcolor="#F0F0F4", linecolor=BORDER)
    return fig


CHART_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {"format": "png", "filename": "chart", "scale": 2},
}


def show_figure(fig: go.Figure, height: int = 420, key: str | None = None) -> None:
    # theme=None keeps the colors set by tools.charts instead of Streamlit's defaults.
    from .downloads import chart_filename

    config = {**CHART_CONFIG, "toImageButtonOptions": {
        **CHART_CONFIG["toImageButtonOptions"], "filename": chart_filename(fig.layout.title.text)}}
    st.plotly_chart(style_figure(fig, height), theme=None, width="stretch", key=key, config=config)
