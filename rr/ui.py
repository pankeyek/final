"""
Look and feel of Retention Radar: one stylesheet, small text labels, aligned HTML tables and an Altair theme.

Design rules (from the team's design direction): editorial and restrained; hierarchy from typography and
layout rather than cards; thin dividers; one accent (#546BFA); every number carries a small source label:
    Reported   = what employees answered (survey count)
    Estimated  = what the model infers from workplace answers only
    Pattern    = an association found by the analysis (not a cause)
"""
import html

import altair as alt
import streamlit as st

ACCENT = "#546BFA"
INK = "#1B2440"
MUTED = "#5B6478"
FAINT = "#8A92A6"
RULE = "#E3E6EC"
WASH = "#F5F6F8"

# One colour per destination, the same everywhere (matches the mid-point deck).
DEST_COLORS = {"outside": "#D9622B", "fedjob": "#1A9E70", "other": "#A3AABB"}

FONT = "Public Sans"
CHART_FONT = "Public Sans, Helvetica Neue, Arial, sans-serif"


# =====================================================================================================
# STYLESHEET
# =====================================================================================================
CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1240px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
h1 {{ font-size: 2.15rem !important; font-weight: 600 !important; line-height: 1.15 !important;
      padding-top: 0.2rem !important; }}
h3 {{ font-size: 1.2rem !important; font-weight: 600 !important; }}
[data-testid="stCaptionContainer"] p {{ color: {MUTED}; }}
hr {{ margin: 1.4rem 0 1.2rem 0 !important; border-color: {RULE} !important; }}

.rr-eyebrow {{ font-size: 0.74rem; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase;
              color: {ACCENT}; margin-bottom: 0.15rem; }}
.rr-lede {{ font-size: 1.02rem; color: {MUTED}; max-width: 62ch; margin: 0.1rem 0 0.4rem 0; line-height: 1.5; }}
.rr-meta {{ font-size: 0.86rem; color: {MUTED}; margin: 0.2rem 0 1rem 0; }}
.rr-meta b {{ color: {INK}; font-weight: 600; }}

.rr-section {{ display: flex; align-items: baseline; gap: 0.6rem; margin: 0.4rem 0 0.15rem 0;
              border-top: 1px solid {RULE}; padding-top: 1.1rem; }}
.rr-section h4 {{ font-family: "{FONT}", sans-serif; font-size: 1.02rem; font-weight: 650; color: {INK};
                 margin: 0; padding: 0; }}
.rr-note {{ font-size: 0.84rem; color: {MUTED}; margin: 0.15rem 0 0.7rem 0; max-width: 78ch; line-height: 1.5; }}

.rr-tag {{ display: inline-block; font-size: 0.64rem; font-weight: 650; letter-spacing: 0.08em;
          text-transform: uppercase; padding: 1px 5px; border-radius: 3px; border: 1px solid; line-height: 1.5;
          vertical-align: 2px; white-space: nowrap; }}
.rr-tag.reported {{ color: {INK}; border-color: #B9BFCC; }}
.rr-tag.estimated {{ color: {ACCENT}; border-color: #B7C1FD; }}
.rr-tag.pattern {{ color: #7A5A12; border-color: #E3CF9D; }}

.rr-start {{ border-left: 3px solid {ACCENT}; padding: 0.2rem 0 0.2rem 1rem; margin: 0.6rem 0 0.4rem 0; }}
.rr-start .k {{ font-size: 0.72rem; font-weight: 650; letter-spacing: 0.09em; text-transform: uppercase;
               color: {ACCENT}; }}
.rr-start .v {{ font-size: 1.08rem; color: {INK}; line-height: 1.5; max-width: 78ch; }}

table.rr {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; color: {INK};
           font-variant-numeric: tabular-nums; }}
table.rr th {{ font-size: 0.7rem; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase;
              color: {MUTED}; text-align: right; padding: 0 0.7rem 0.45rem 0.7rem;
              border-bottom: 1px solid {INK}; vertical-align: bottom; }}
table.rr th:first-child, table.rr td:first-child {{ text-align: left; padding-left: 0; }}
table.rr td {{ padding: 0.55rem 0.7rem; border-bottom: 1px solid {RULE}; text-align: right; vertical-align: middle; }}
table.rr td.l {{ text-align: left; }}
table.rr tr.em td {{ font-weight: 650; }}
table.rr .sub {{ color: {FAINT}; font-size: 0.8rem; }}
table.rr .bar {{ display: inline-block; height: 8px; background: {ACCENT}; border-radius: 1px; vertical-align: middle; }}
table.rr .barwrap {{ display: inline-block; width: 120px; background: {WASH}; height: 8px; margin-right: 0.5rem;
                    vertical-align: middle; text-align: left; }}
.up {{ color: #B4441A; }} .down {{ color: #17805B; }} .flat {{ color: {MUTED}; }}

.rr-follow {{ border-top: 1px solid {RULE}; padding: 0.8rem 0; display: grid;
             grid-template-columns: 15rem 1fr; gap: 1.2rem; }}
.rr-follow .t {{ font-weight: 650; color: {INK}; font-size: 0.95rem; }}
.rr-follow .d {{ color: {MUTED}; font-size: 0.85rem; margin-top: 0.2rem; line-height: 1.45; }}
.rr-follow .a {{ color: {INK}; font-size: 0.92rem; line-height: 1.55; }}
.rr-follow .a ul {{ margin: 0; padding-left: 1.1rem; }}

[data-testid="stSidebar"] .rr-side {{ font-size: 0.8rem; color: {MUTED}; line-height: 1.5; }}
[data-testid="stSidebar"] .rr-side b {{ color: {INK}; }}
[data-testid="stToolbar"] {{ visibility: hidden; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# =====================================================================================================
# TEXT HELPERS
# =====================================================================================================
def tag(kind):
    """kind: 'reported' | 'estimated' | 'pattern'."""
    return f'<span class="rr-tag {kind}">{kind}</span>'


def esc(s):
    return html.escape(str(s))


def page_header(eyebrow, title, lede=None, meta=None):
    st.markdown(f'<div class="rr-eyebrow">{esc(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title, anchor=False)
    if lede:
        st.markdown(f'<p class="rr-lede">{lede}</p>', unsafe_allow_html=True)
    if meta:
        st.markdown(f'<div class="rr-meta">{meta}</div>', unsafe_allow_html=True)


def section(title, kinds=(), note=None):
    tags = " ".join(tag(k) for k in kinds)
    st.markdown(f'<div class="rr-section"><h4>{esc(title)}</h4>{tags}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<p class="rr-note">{note}</p>', unsafe_allow_html=True)


def pct(v, digits=1):
    if v is None or v != v:
        return "–"
    return f"{v:.{digits}f}%"


def pts(v, digits=1):
    if v is None or v != v:
        return "–"
    cls = "up" if v > 0.05 else ("down" if v < -0.05 else "flat")
    return f'<span class="{cls}">{v:+.{digits}f}</span>'


def gap(v, digits=2):
    """Difference in average answer: below the reference (worse) in orange, above in green."""
    if v is None or v != v:
        return "–"
    cls = "up" if v < -0.05 else ("down" if v > 0.05 else "flat")
    return f'<span class="{cls}">{v:+.{digits}f}</span>'


def bar(v, vmax, color=ACCENT):
    if v is None or v != v:
        return ""
    w = max(0.0, min(1.0, v / vmax)) * 120
    return f'<span class="barwrap"><span class="bar" style="width:{w:.0f}px;background:{color}"></span></span>'


def table(headers, rows, emph_rows=()):
    """headers: list of html strings; rows: list of lists of html strings (first cell left-aligned)."""
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for i, r in enumerate(rows):
        cls = ' class="em"' if i in emph_rows else ""
        tds = "".join(("<td class='l'>" if j == 0 else "<td>") + f"{c}</td>" for j, c in enumerate(r))
        body.append(f"<tr{cls}>{tds}</tr>")
    st.markdown(f'<table class="rr"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table>',
                unsafe_allow_html=True)


# =====================================================================================================
# CHART THEME
# =====================================================================================================
def _theme():
    return {"config": {
        "font": CHART_FONT,
        "background": "transparent",
        "view": {"stroke": None},
        "axis": {"labelOverlap": False, "labelColor": MUTED, "titleColor": MUTED, "labelFontSize": 12, "titleFontSize": 11,
                 "titleFontWeight": 600, "gridColor": "#EEF0F3", "domainColor": RULE, "tickColor": RULE},
        "legend": {"labelColor": MUTED, "titleColor": MUTED, "labelFontSize": 12, "titleFontSize": 11,
                   "orient": "top", "symbolType": "square"},
        "header": {"labelColor": INK},
    }}


alt.themes.register("rr", _theme)
alt.themes.enable("rr")
