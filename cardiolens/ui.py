"""Small visual helpers for the CardioLens Streamlit application."""
from __future__ import annotations

from html import escape

import plotly.graph_objects as go
import streamlit as st

NAVY = "#10243A"
TEAL = "#008C82"
CORAL = "#E47C68"
BLUE = "#6C8CA5"
MUTED = "#687A8D"
GRID = "#E8EDF2"
PALETTE = [TEAL, CORAL, BLUE, "#B19ACA", "#D2AE70"]

CSS = """
<style>
  /* Inherit the active Streamlit foreground; tint surfaces relative to it. */
  html, body, [class*="css"] { font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
  .block-container { max-width: 1440px; padding-top: 5rem; padding-bottom: 3.5rem; }
  [data-testid="stSidebar"] > div:first-child { padding-top: 1.65rem; }
  [data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: .64rem .65rem; margin: .16rem 0; border-radius: 9px;
    transition: background .15s ease;
  }
  [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(128,128,128,.13); }
  [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: rgba(0,140,130,.18); }
  [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p { font-size: .94rem; }
  h1, h2, h3 { color: inherit; letter-spacing: -.025em; }
  h1 { font-size: 2.4rem !important; line-height: 1.18 !important; font-weight: 720 !important; }
  h2 { font-size: 1.52rem !important; font-weight: 680 !important; }
  h3 { font-size: 1.15rem !important; font-weight: 650 !important; }
  .cl-brand { display:flex; align-items:center; gap:11px; margin: .4rem 0 2.5rem; }
  .cl-logo { width:38px; height:38px; background:#008c82; border-radius:11px; display:flex; align-items:center; justify-content:center; }
  .cl-brand-name { font-size:1.52rem; font-weight:740; letter-spacing:-.045em; color:inherit; }
  .cl-brand-sub { font-size:.65rem; letter-spacing:.17em; text-transform:uppercase; color:inherit; opacity:.8; margin-top:1px; }
  .cl-nav-label { color:inherit; opacity:.8; font-size:.65rem; letter-spacing:.18em; font-weight:700; margin:0 0 .6rem .65rem; }
  .cl-sidebar-note { border-top:1px solid rgba(128,128,128,.35); margin-top:2.8rem; padding-top:1.25rem; font-size:.76rem; line-height:1.7; color:inherit; opacity:.82; }
  .cl-sidebar-dot { display:inline-block; width:7px; height:7px; background:#51c8b4; border-radius:50%; margin-right:6px; }
  .cl-eyebrow { font-size:.69rem; text-transform:uppercase; letter-spacing:.16em; font-weight:750; color:inherit; color:color-mix(in srgb, currentColor 55%, #008c82); margin-bottom:.65rem; }
  .cl-page-subtitle { color:inherit; opacity:.85; max-width:850px; line-height:1.65; font-size:1rem; margin:.1rem 0 1.8rem; }
  .cl-hero { position:relative; overflow:hidden; min-height:265px; background:linear-gradient(115deg,#10243a 0%,#12394b 65%,#0b5359 100%); border-radius:20px; padding:37px 42px 34px; margin: .1rem 0 1.5rem; }
  .cl-hero .cl-eyebrow { color:#80d5c6; margin-bottom:1rem; }
  .cl-hero h1 { color:#fff; font-size:2.65rem !important; max-width:630px; line-height:1.12 !important; margin:0 0 1rem; padding:0; letter-spacing:-.045em; }
  .cl-hero p { color:#bdd0dd; font-size:.98rem; line-height:1.7; max-width:570px; margin:0; }
  .cl-hero-art { position:absolute; right:0; top:0; width:35%; height:100%; opacity:.6; pointer-events:none; }
  .cl-hero-copy { position:relative; z-index:1; max-width:73%; }
  .cl-chip-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:1.2rem; }
  .cl-chip { display:inline-block; color:#cce0e9; border:1px solid #486375; border-radius:20px; font-size:.7rem; padding:.24rem .7rem; }
  .cl-metric { background:rgba(128,128,128,.07); border:1px solid rgba(128,128,128,.28); border-radius:13px; padding:1.15rem 1.3rem; min-height:132px; margin-bottom:1rem; }
  .cl-metric-label { font-size:.7rem; font-weight:700; letter-spacing:.075em; text-transform:uppercase; color:inherit; }
  .cl-metric-value { font-size:2rem; font-weight:720; line-height:1.3; color:inherit; letter-spacing:-.04em; margin:.27rem 0 .15rem; }
  .cl-metric-text { font-size:1.35rem; line-height:1.9; letter-spacing:-.025em; }
  .cl-metric-note { font-size:.73rem; color:inherit; opacity:.8; line-height:1.3; }
  .cl-section { display:flex; justify-content:space-between; align-items:baseline; gap:12px; margin:1.2rem 0 .25rem; }
  .cl-section h2 { margin:0; padding:0; }
  .cl-section span { font-size:.75rem; color:inherit; opacity:.8; }
  .cl-card { background:rgba(128,128,128,.07); border:1px solid rgba(128,128,128,.28); border-radius:13px; padding:1.2rem 1.3rem; margin:.4rem 0 .8rem; }
  .cl-card h3 { font-size:1rem !important; margin:0 0 .5rem; padding:0; }
  .cl-card p { font-size:.87rem; line-height:1.65; color:inherit; margin:0; }
  .cl-card-index { display:inline-flex; align-items:center; justify-content:center; width:27px; height:27px; border-radius:8px; background:rgba(0,140,130,.16); color:inherit; font-size:.75rem; font-weight:750; margin-bottom:.7rem; }
  .cl-notice { border-left:3px solid #008c82; background:rgba(0,140,130,.12); border-radius:0 8px 8px 0; padding:.85rem 1rem; color:inherit; font-size:.83rem; line-height:1.6; margin:1rem 0; }
  .cl-result { background:rgba(0,140,130,.10); border:1px solid rgba(0,140,130,.4); border-radius:15px; padding:1.4rem 1.6rem; margin:1.2rem 0; }
  .cl-result .cl-metric-value { font-size:2.5rem; }
  .cl-divider { height:1px; background:rgba(128,128,128,.28); margin:1.5rem 0; }
  .cl-footer { color:inherit; opacity:.8; font-size:.72rem; margin-top:2.4rem; border-top:1px solid rgba(128,128,128,.28); padding-top:1rem; }
  [data-testid="stForm"] { border:1px solid rgba(128,128,128,.28); border-radius:14px; background:rgba(128,128,128,.04); padding:1.3rem; }
  [data-testid="stDataFrame"] { border-radius:10px; }
  [data-testid="stMetric"] { background:rgba(128,128,128,.07); padding:1rem; border:1px solid rgba(128,128,128,.28); border-radius:12px; }
  [data-testid="stExpander"] { border-radius:11px; }
  [data-testid="stTabs"] button { font-size:.9rem; }
  [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button { border-radius:8px; font-weight:600; }
  [data-testid="stAlert"] { border-radius:10px; }
  @media (max-width: 900px) {
    .cl-hero { padding:28px; }
    .cl-hero h1 { font-size:2.15rem !important; }
    .cl-hero-copy { max-width:87%; }
    .cl-hero-art { opacity:.26; width:45%; }
  }
  @media (max-width: 600px) {
    .block-container { padding-top:5rem; padding-left:1.1rem; padding-right:1.1rem; }
    h1 { font-size:2rem !important; }
    .cl-hero { min-height:0; padding:26px 22px; border-radius:15px; }
    .cl-hero h1 { font-size:2rem !important; }
    .cl-hero-copy { max-width:100%; }
    .cl-hero-art { display:none; }
    .cl-hero p { font-size:.9rem; }
    .cl-metric { min-height:116px; margin-bottom:.35rem; }
    .cl-metric-value { font-size:1.75rem; }
    .cl-section { display:block; }
  }
</style>
"""


def inject_styles():
    st.markdown(CSS, unsafe_allow_html=True)


def brand():
    st.markdown('''<div class="cl-brand"><div class="cl-logo"><svg width="25" height="25" viewBox="0 0 26 26" aria-hidden="true"><path d="M2 14h5l3-7 4 13 3-8 2 2h5" fill="none" stroke="white" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg></div><div><div class="cl-brand-name">CardioLens</div><div class="cl-brand-sub">Data, explained</div></div></div>''', unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str):
    st.markdown(f'<div class="cl-eyebrow">{escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="cl-page-subtitle">{escape(subtitle)}</div>', unsafe_allow_html=True)


def hero():
    st.markdown('''<div class="cl-hero"><svg class="cl-hero-art" viewBox="0 0 360 280" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><defs><pattern id="grid" width="30" height="30" patternUnits="userSpaceOnUse"><path d="M 30 0 L 0 0 0 30" fill="none" stroke="#3c6e7a" stroke-width=".5"/></pattern></defs><rect width="360" height="280" fill="url(#grid)"/><circle cx="242" cy="132" r="98" fill="none" stroke="#4c8d94" stroke-width="1"/><circle cx="242" cy="132" r="72" fill="none" stroke="#4c8d94" stroke-width="1"/><path d="M0 149h95l21-31 23 67 30-115 35 156 31-96 20 19h105" fill="none" stroke="#75d9c5" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/><circle cx="255" cy="149" r="5" fill="#bdffef"/></svg><div class="cl-hero-copy"><div class="cl-eyebrow">A clearer view of health data</div><h1>See the patterns.<br>Understand the prediction.</h1><p>Explore 100,000 synthetic profiles, compare machine-learning models, and discover what shapes their predictions.</p><div class="cl-chip-row"><span class="cl-chip">Interactive analytics</span><span class="cl-chip">Explainable models</span><span class="cl-chip">Educational demo</span></div></div></div>''', unsafe_allow_html=True)


def metric(label, value, note=""):
    value_class = "cl-metric-value cl-metric-text" if len(str(value)) > 14 else "cl-metric-value"
    st.markdown(f'<div class="cl-metric"><div class="cl-metric-label">{escape(str(label))}</div><div class="{value_class}">{escape(str(value))}</div><div class="cl-metric-note">{escape(str(note))}</div></div>', unsafe_allow_html=True)


def section(title, note=""):
    st.markdown(f'<div class="cl-section"><h2>{escape(title)}</h2><span>{escape(note)}</span></div>', unsafe_allow_html=True)


def card(title, body, index=None):
    badge = f'<span class="cl-card-index">{escape(str(index))}</span>' if index is not None else ""
    st.markdown(f'<div class="cl-card">{badge}<h3>{escape(title)}</h3><p>{escape(body)}</p></div>', unsafe_allow_html=True)


def notice(text):
    st.markdown(f'<div class="cl-notice">{escape(text)}</div>', unsafe_allow_html=True)


def style_plot(fig, height=330, legend=True):
    fig.update_layout(
        template=None, height=height,
        margin=dict(l=12, r=15, t=20, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12),
        colorway=PALETTE, showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(zeroline=False, title_font_size=12)
    fig.update_yaxes(zeroline=False, title_font_size=12)
    return fig


def plot(fig, key=None, height=330, legend=True):
    st.plotly_chart(style_plot(fig, height, legend), width="stretch",
                    theme="streamlit", config={"displayModeBar": False}, key=key)


def label_donut(count0, count1):
    fig = go.Figure(go.Pie(labels=["Label 0", "Label 1"], values=[count0, count1],
                           hole=.76, marker=dict(colors=[TEAL, CORAL], line=dict(width=0)),
                           textinfo="none", sort=False, hovertemplate="%{label}<br>%{value:,} records · %{percent}<extra></extra>"))
    n = count0 + count1
    fig.update_layout(annotations=[dict(text=f"<b>{count1 / n:.1%}</b><br><span style='font-size:12px'>label 1</span>" if n else "No records", x=.5, y=.5, showarrow=False, font_size=26)])
    return fig
