
import sys
import os
import html
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WATER_HERO_PATH = ROOT / "frontend" / "assets" / "water-hero.png"
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import httpx

from src.config import ARTIFACT_DIR, CLASSES, FEATURES, PARTIAL_FEATURES
from src.data import dataset_summary, load_dataset
from src.services import DecisionService, pollution_hypotheses, recommendations
from src.wqi import load_rules

st.set_page_config(page_title="Water Quality Classification System", page_icon="💧", layout="wide", initial_sidebar_state="expanded")

NAV_ITEMS = [
    "Home", "Analyze Water", "AI Explanation", "Pollution Insights",
    "What-If Simulator", "Recommendations", "Quick Screening",
    "Historical Samples", "About the System",
]
NAV_ICONS = {
    "Home": '<path d="m3 10 9-7 9 7"/><path d="M5 9v12h14V9"/><path d="M9 21v-7h6v7"/>',
    "Analyze Water": '<path d="M4 19V5M4 19h16"/><path d="m7 14 3-3 3 2 5-6"/>',
    "AI Explanation": '<path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z"/><path d="m19 16 .8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z"/>',
    "Pollution Insights": '<path d="M5 20V10M10 20V5M15 20v-8M20 20V8"/>',
    "What-If Simulator": '<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="9" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="7" cy="18" r="2"/>',
    "Recommendations": '<path d="M9 18h6M10 22h4M8.5 14.5A7 7 0 1 1 15.5 14.5c-.9.7-1.5 1.4-1.5 2.5h-4c0-1.1-.6-1.8-1.5-2.5Z"/>',
    "Quick Screening": '<path d="M9 3h6M10 3v6l-5.2 9.1A2 2 0 0 0 6.5 21h11a2 2 0 0 0 1.7-2.9L14 9V3"/><path d="M8 16h8"/>',
    "Historical Samples": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "About the System": '<path d="M7 3h7l4 4v14H7z"/><path d="M14 3v5h5M10 13h5M10 17h5"/>',
}
DEFAULTS = {
    "Temperature": 27.0, "DO": 5.5, "pH": 7.2, "Conductivity": 800.0,
    "BOD": 8.0, "Nitrate": 6.0, "Fecal_Coliform": 1800.0, "Total_Coliform": 8000.0,
}
LABELS = {
    "Temperature": ("Temperature", "°C", "Water temperature at the sampling point."),
    "DO": ("Dissolved Oxygen", "mg/L", "Oxygen available in the water."),
    "pH": ("pH", "pH units", "Acidity or alkalinity measurement."),
    "Conductivity": ("Conductivity", "µS/cm", "Electrical conductivity; an indicator of dissolved ions."),
    "BOD": ("Biochemical Oxygen Demand", "mg/L", "Oxygen demand associated with biodegradable organic matter."),
    "Nitrate": ("Nitrate", "mg/L", "Measured nitrate concentration."),
    "Fecal_Coliform": ("Fecal Coliform", "MPN/100 mL", "Microbial indicator measurement."),
    "Total_Coliform": ("Total Coliform", "MPN/100 mL", "Total coliform measurement."),
}
QUALITY = {
    "Excellent": ("✓", "#087f68", "Lowest WQI category in this dataset."),
    "Good": ("✓", "#0b7468", "Generally favorable classification from the measured indicators."),
    "Poor": ("!", "#a65b08", "Several measurements may need closer review."),
    "Very Poor": ("⚠", "#c45136", "Elevated concern; confirm with laboratory testing."),
    "Unsuitable": ("×", "#9e3544", "Highest concern category; seek prompt confirmation."),
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#12343B; --heading:#0B2E34; --secondary:#36545B; --muted:#526B72; --teal:#087f78; --mint:#e9f5f1; --line:#dce9e5; --paper:#f6faf8; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
[data-testid="stAppViewContainer"] { background:linear-gradient(180deg,#f7fbf9 0%,#f1f7f5 100%); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#edf5f2; border-right:1px solid #dce9e5; }
h1,h2,h3,h4,h5,h6 { font-family:'Manrope',sans-serif !important; color:var(--heading) !important; letter-spacing:-.025em; }
h1 { font-size:clamp(42px,3.4vw,44px) !important; font-weight:700 !important; line-height:1.2; }
h2 { font-size:34px !important; font-weight:700 !important; line-height:1.25; }
h3 { font-size:24px !important; font-weight:650 !important; line-height:1.3; }
h4 { font-size:23px !important; font-weight:650 !important; line-height:1.35; }
.stMarkdown, [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] { color:var(--ink); }
.stMarkdown p, .stMarkdown li, [data-testid="stMarkdownContainer"] p { color:var(--secondary); font-size:19px; line-height:1.6; }
[data-testid="stCaptionContainer"] p { color:var(--muted); font-size:16px; line-height:1.5; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label, label, .stRadio label, [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color:var(--ink) !important; }
[data-testid="stWidgetLabel"] { font-size:19px; font-weight:550; line-height:1.35; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { font-size:16px; }
[data-testid="stSidebar"] .sidebar-brand { display:flex; align-items:center; gap:.7rem; margin:.1rem 0 1.25rem; padding:.2rem .25rem; }
[data-testid="stSidebar"] .sidebar-brand-mark { width:42px; height:42px; flex:0 0 42px; display:grid; place-items:center; border-radius:14px; background:#D5F0EC; color:#087F78; font-size:25px; }
[data-testid="stSidebar"] .sidebar-brand-title { color:#0B2E34; font:700 21px/1.18 Manrope,sans-serif; letter-spacing:-.02em; }
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"] { border-radius:12px; margin:0 0 .28rem; transition:background .15s ease; }
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"]:hover { background:#E3F1EF; }
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"] [data-testid="column"] { padding:0; }
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"] [data-testid="stMarkdown"],
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"] [data-testid="stMarkdownContainer"] p { margin:0 !important; padding:0 !important; }
[data-testid="stSidebar"] .sidebar-nav-icon { display:flex; align-items:center; justify-content:center; height:44px; color:#36545B; }
[data-testid="stSidebar"] .sidebar-nav-icon svg { display:block; width:21px; height:21px; fill:none; stroke:currentColor; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round; }
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"] div.stButton > button {
  width:100%; min-height:44px; padding:.35rem .4rem; border:0 !important; border-radius:10px;
  background:transparent !important; box-shadow:none !important; color:#12343B !important;
  font-size:17px !important; font-weight:600 !important; line-height:1.3; text-align:left;
  justify-content:flex-start; white-space:nowrap;
}
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"] div.stButton > button:hover { color:#0B2E34 !important; background:transparent !important; }
[data-testid="stSidebar"] .st-key-sidebar-nav-home-active,
[data-testid="stSidebar"] .st-key-sidebar-nav-analyze-water-active,
[data-testid="stSidebar"] .st-key-sidebar-nav-ai-explanation-active,
[data-testid="stSidebar"] .st-key-sidebar-nav-pollution-insights-active,
[data-testid="stSidebar"] .st-key-sidebar-nav-what-if-simulator-active,
[data-testid="stSidebar"] .st-key-sidebar-nav-recommendations-active,
[data-testid="stSidebar"] .st-key-sidebar-nav-quick-screening-active,
[data-testid="stSidebar"] .st-key-sidebar-nav-historical-samples-active,
[data-testid="stSidebar"] .st-key-sidebar-nav-about-the-system-active { background:#D5F0EC; border:1px solid #C0E6E0; }
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"][class*="-active"] .sidebar-nav-icon { color:#08766D; }
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"][class*="-active"] div.stButton > button { color:#064F4B !important; font-weight:700 !important; }
[data-testid="stSidebar"] [class*="st-key-sidebar-nav-"] div.stButton > button:focus-visible { outline:3px solid #087F78; outline-offset:2px; }
[data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"] { color:var(--ink) !important; }
[data-testid="stMetricLabel"] { font-size:19px; }
[data-testid="stMetricValue"] { font-size:26px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color:var(--heading) !important; font-size:20px; font-weight:650; line-height:1.35; }
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] { color:var(--ink); font-size:18px; }
[data-testid="stAlert"] p, [data-testid="stAlert"] [data-testid="stMarkdownContainer"] { color:var(--ink) !important; }
[data-testid="stAlert"] p { font-size:18px; line-height:1.5; }
[data-testid="stDataFrame"], [data-testid="stTable"] { color:var(--ink); font-size:18px; }
[data-testid="stDataFrame"] { --gdg-font-family:'DM Sans',sans-serif; --gdg-font-size:18px; }
[data-testid="stTable"] th, [data-testid="stDataFrame"] th { color:var(--heading); font-size:19px; font-weight:650; }
[data-testid="stTable"] td, [data-testid="stDataFrame"] td { color:var(--ink); font-size:18px; }
input, textarea, [data-baseweb="select"] *, [data-baseweb="input"] *, [data-baseweb="textarea"] * { color:var(--ink); font-size:19px; }
div[data-testid="stNumberInput"] input {
  color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF; caret-color:#FFFFFF;
  font-size:20px !important; font-weight:550 !important;
}
div[data-testid="stNumberInput"] input::selection { color:#FFFFFF; background:#0b625d; }
div[data-testid="stNumberInput"] button { color:#FFFFFF !important; }
div[data-testid="stNumberInput"] button svg { color:#FFFFFF; fill:#FFFFFF; stroke:#FFFFFF; }
button, [data-testid="stDownloadButton"] button { font-size:19px !important; }
div.stButton > button { border-radius:12px; min-height:3.4rem; border:1px solid #087f78; background:#087f78; color:white; font-size:19px; font-weight:700; line-height:1.3; padding:.7rem 1.25rem; }
div.stButton > button:hover { background:#056861; border-color:#056861; color:white; }
div[data-testid="stFormSubmitButton"] button { width:100%; }
.hero { background:radial-gradient(circle at 82% 25%,rgba(151,220,196,.35),transparent 26%),linear-gradient(120deg,#103d44,#087f78 67%,#25a18e); border-radius:26px; padding:3.3rem 3.4rem; color:white; box-shadow:0 18px 50px rgba(13,70,67,.15); margin:.8rem 0 1.8rem; }
.hero h1 { color:white !important; font-size:clamp(42px,3.6vw,46px) !important; font-weight:700 !important; line-height:1.15; max-width:780px; margin:.9rem 0 1.2rem; }
.hero p { color:#e4f5ef; font-size:20px; line-height:1.5; max-width:760px; }
.eyebrow { text-transform:uppercase; letter-spacing:.12em; font-size:17px; font-weight:700; color:#b5f0dd; }
.card { background:white; border:1px solid var(--line); border-radius:18px; padding:1.6rem 1.55rem; box-shadow:0 5px 20px rgba(25,65,63,.045); min-height:185px; }
.card h3 { font-size:21px !important; margin:.4rem 0 .7rem; font-weight:700 !important; line-height:1.35; }
.card p { color:var(--secondary); line-height:1.5; margin:0; font-size:19px; }
.step { font-size:20px; font-weight:700; letter-spacing:.04em; line-height:1.3; color:#0b625d; margin-bottom:.35rem; }
.section-kicker { color:#0b625d; text-transform:uppercase; letter-spacing:.08em; font-weight:700; font-size:17px; margin-bottom:.4rem; }
.result-card { color:white; border-radius:22px; padding:1.6rem 1.8rem; margin:.7rem 0 1rem; }
.result-card .result-label { color:rgba(255,255,255,.92); text-transform:uppercase; font-size:16px; letter-spacing:.1em; font-weight:800; }
.result-card .result-class { color:white; font:800 40px 'Manrope',sans-serif; line-height:1.15; margin:.35rem 0; }
.result-card .result-copy { color:#fff; margin:0; font-size:18px; line-height:1.55; }
.status-pill { display:inline-block; border-radius:999px; background:#e8f5f1; color:#11685f; padding:.5rem .9rem; font-size:16px; font-weight:800; }
.notice { background:#fff8e9; border:1px solid #f2dfb4; border-radius:13px; padding:1rem 1.1rem; color:#59420d; font-size:18px; line-height:1.55; }
.muted { color:var(--muted); font-size:16px; }
.param-card { background:#fff; border:1px solid #dce9e5; border-radius:15px; padding:1rem 1.05rem; margin-bottom:.7rem; }
.param-card strong { font-family:'Manrope',sans-serif; }
.param-card .muted { font-size:17px; }
.param-value { font-size:24px; font-weight:700; color:#087f78; margin:.3rem 0; }
.flow-arrow { text-align:center; font-size:1.25rem; color:#36545B; padding-top:1.6rem; }
@media (max-width: 900px) {
  .hero { padding:2rem 1.5rem; }
  h1, .hero h1 { font-size:42px !important; }
  h2 { font-size:30px !important; }
  .card { min-height:0; }
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
body:has(.st-key-entry-page) [data-testid="stSidebar"] { display:none !important; }
.st-key-entry-page { position:relative; left:50%; max-width:none !important; width:100vw; margin:0 0 0 -50vw !important; padding:0 !important; }
body:has(.st-key-entry-page) section.main > div.block-container { max-width:none !important; padding:0 !important; }
.st-key-entry-header { box-sizing:border-box; width:100%; margin:0; padding:.1rem 1rem; border-radius:0; }
.st-key-entry-header [data-testid="stHorizontalBlock"] { justify-content:center; gap:.25rem; }
.entry-brand { color:#0B2E34; font:700 20px/1.2 Manrope,sans-serif; letter-spacing:.04em; padding:.65rem .2rem; }
.entry-nav-current { color:#FFFFFF; font:700 18px/1.4 'DM Sans',sans-serif; text-align:center; padding:.55rem .7rem; border-bottom:3px solid #FFFFFF; }
.st-key-entry-header div.stButton > button { background:transparent !important; color:#12343B !important; border:0 !important; border-bottom:3px solid transparent !important; border-radius:0 !important; box-shadow:none !important; min-height:3rem !important; padding:.45rem .3rem !important; font-size:18px !important; font-weight:700 !important; }
.st-key-entry-header div.stButton > button:hover { background:#e9f5f1 !important; border-bottom-color:#087f78 !important; }
.st-key-landing-hero, .st-key-login-hero { position:relative; margin:.25rem 0 2rem; }
.st-key-landing-hero [data-testid="stImage"], .st-key-login-hero [data-testid="stImage"] { width:100%; overflow:hidden; border-radius:24px; }
.st-key-landing-hero [data-testid="stImage"] { height:min(70vh,700px); min-height:480px; }
.st-key-login-hero [data-testid="stImage"] { height:min(55vh,540px); min-height:380px; }
.st-key-landing-hero [data-testid="stImage"] img, .st-key-login-hero [data-testid="stImage"] img { display:block; width:100%; height:100%; object-fit:cover; filter:brightness(.72); }
.st-key-landing-hero [data-testid="stImage"] img { object-position:center 58%; }
.st-key-login-hero [data-testid="stImage"] img { object-position:center 72%; }
.water-hero-copy { position:absolute; inset:0; z-index:2; display:flex; align-items:center; padding:clamp(2rem,6vw,5.5rem); border-radius:24px; }
.water-hero-scrim { position:absolute; inset:0; border-radius:24px; background:linear-gradient(90deg,rgba(4,27,34,.78) 0%,rgba(4,27,34,.52) 48%,rgba(4,27,34,.08) 100%); }
.water-hero-content { position:relative; z-index:1; max-width:850px; }
.water-hero-eyebrow { color:#D7F4EB; font:700 17px/1.3 'DM Sans',sans-serif; letter-spacing:.12em; text-transform:uppercase; margin-bottom:1rem; }
.water-hero-title { color:#FFFFFF !important; font:700 46px/1.15 Manrope,sans-serif !important; letter-spacing:-.02em; margin:0 0 1.2rem; max-width:790px; text-wrap:balance; }
.water-hero-description { color:#FFFFFF !important; font:400 20px/1.5 'DM Sans',sans-serif !important; max-width:700px; margin:0; }
.water-login-title { color:#FFFFFF !important; font:700 40px/1.15 Manrope,sans-serif !important; margin:0 0 .75rem; }
.water-login-subtitle { color:#FFFFFF !important; font:500 20px/1.5 'DM Sans',sans-serif !important; margin:0; }
.st-key-landing-intro { padding:1.5rem 0 .5rem; }
.landing-intro-title { color:#0B2E34; font:700 34px/1.2 Manrope,sans-serif; margin:0 0 .75rem; }
.landing-intro-copy { color:#36545B; font:400 19px/1.55 'DM Sans',sans-serif; max-width:900px; margin:0 0 1.5rem; }
.st-key-login-panel { box-sizing:border-box; width:min(680px,100%); margin:0 auto 3rem; padding:clamp(1.5rem,4vw,2.5rem); background:#FFFFFF; border:1px solid #DCE9E5; border-radius:22px; box-shadow:0 14px 40px rgba(25,65,63,.09); }
.st-key-login-panel h2 { font-size:32px !important; margin:.2rem 0 .55rem; }
.st-key-login-panel [data-testid="stWidgetLabel"] { font-size:18px !important; }
.st-key-login-panel input { font-size:18px !important; }
.login-note { color:#526B72; font:400 16px/1.5 'DM Sans',sans-serif; margin:.2rem 0 1rem; }
.st-key-login-actions div.stButton > button, .st-key-login-signup div.stButton > button { background:transparent !important; color:#08766D !important; border:0 !important; box-shadow:none !important; min-height:2.4rem !important; padding:.25rem .2rem !important; font-size:17px !important; font-weight:700 !important; }
.st-key-login-submit div.stButton > button { width:100%; min-height:3.2rem; }
.st-key-login-signup { display:flex; align-items:center; gap:.5rem; margin-top:.75rem; }
.login-signup-copy { color:#36545B; font:400 17px/1.4 'DM Sans',sans-serif; }
.st-key-landing-cta div.stButton > button { min-width:190px; }
.st-key-entry-header { background:#087fbc; padding:.15rem 1rem; border-radius:12px; }
.st-key-entry-header .entry-brand { color:#fff; }
.st-key-entry-header .entry-nav-current { color:#fff; border-bottom-color:#fff; }
.st-key-entry-header .entry-nav-current { white-space:nowrap; }
.st-key-entry-header .entry-nav-login-current { background:#0877B6; border:0; border-radius:999px; margin:.45rem auto; padding:.75rem .4rem; }
.st-key-entry-header div.stButton > button,
.st-key-entry-header div.stButton > button p { color:#fff !important; -webkit-text-fill-color:#fff !important; white-space:nowrap !important; }
.st-key-entry-header div.stButton > button:hover { background:rgba(255,255,255,.14) !important; border-bottom-color:#fff !important; }
.st-key-entry-header { height:68px; min-height:68px; background:#087fe5; padding:.1rem 1rem; border-radius:0; }
.st-key-entry-header [data-testid="stHorizontalBlock"] { width:min(280px,100%); margin:0 auto; }
.st-key-entry-header [data-testid="column"] { flex:1 1 50% !important; }
.st-key-entry-header [data-testid="column"] { min-width:0 !important; }
.st-key-entry-header .entry-nav-current { height:54px; box-sizing:border-box; padding:.85rem .5rem .55rem; }
.st-key-entry-header div.stButton > button { width:100%; height:54px; min-height:54px !important; padding:.8rem .5rem !important; }
.st-key-entry-header div.stButton > button { white-space:nowrap !important; }
.landing-reference-hero { position:relative; display:flex; align-items:center; justify-content:center; box-sizing:border-box; width:100%; height:calc(100vh - 68px); min-height:560px; margin:0; overflow:hidden; background-size:cover; background-position:center 55%; background-repeat:no-repeat; }
.st-key-entry-page [data-testid="stMarkdown"]:has(.landing-reference-hero) { margin:0 !important; padding:0 !important; }
.landing-reference-hero::before { content:""; position:absolute; inset:0; background:linear-gradient(180deg,rgba(3,27,43,.12),rgba(3,27,43,.28)); }
.landing-reference-title { position:relative; z-index:1; width:min(1100px,92%); margin:0; color:#fff !important; text-align:center; font:700 clamp(38px,4.2vw,54px)/1.16 Manrope,sans-serif !important; letter-spacing:.005em; text-shadow:0 2px 16px rgba(0,23,39,.58); }
.st-key-authenticated-header { background:#087fbc; border-radius:12px; padding:.15rem 1rem; margin:.25rem 0 1rem; }
.st-key-authenticated-header, .st-key-authenticated-header p { color:#fff !important; }
.st-key-authenticated-header div.stButton > button { color:#fff !important; background:transparent !important; border-color:transparent !important; }
.st-key-authenticated-header div.stButton > button:hover { background:rgba(255,255,255,.14) !important; }
.st-key-auth-panel { box-sizing:border-box; width:min(680px,100%); margin:0 auto 3rem; padding:clamp(1.5rem,4vw,2.5rem); background:#fff; border:1px solid #DCE9E5; border-radius:22px; box-shadow:0 14px 40px rgba(25,65,63,.09); }
.st-key-auth-panel h2 { font-size:30px !important; margin:.2rem 0 .55rem; }
.st-key-auth-panel [data-testid="stWidgetLabel"] { font-size:18px !important; }
.st-key-auth-panel input { font-size:18px !important; }
.auth-intro { color:#526B72; font:400 16px/1.5 'DM Sans',sans-serif; margin:.2rem 0 1rem; }
.st-key-auth-footer { display:flex; align-items:center; gap:.5rem; margin-top:.75rem; }
.auth-footer-copy { color:#36545B; font:400 17px/1.4 'DM Sans',sans-serif; }
.st-key-login-hero { margin:0 !important; padding:0 !important; }
.st-key-login-hero [data-testid="stMarkdown"] { margin:0 !important; padding:0 !important; }
.auth-water-hero { position:relative; display:flex; align-items:center; justify-content:center; box-sizing:border-box; width:100%; height:48vh; min-height:340px; max-height:500px; overflow:hidden; background-size:cover; background-position:center 62%; background-repeat:no-repeat; }
.auth-water-hero::before { content:""; position:absolute; inset:0; background:rgba(2,35,58,.20); }
.auth-water-copy { position:relative; z-index:1; text-align:center; padding:1.5rem; text-shadow:0 2px 14px rgba(0,20,35,.6); }
.auth-water-copy h1 { color:#fff !important; font:700 clamp(36px,4vw,46px)/1.15 Manrope,sans-serif !important; margin:0 0 .7rem; }
.auth-water-copy p { color:#fff !important; font:500 20px/1.45 'DM Sans',sans-serif; margin:0; }
.st-key-auth-panel { position:relative; z-index:3; width:min(420px,calc(100% - 2rem)); margin:-68px auto 3rem; padding:1.4rem 1.55rem 1.5rem; background:rgba(255,255,255,.96); border:1px solid rgba(255,255,255,.85); border-radius:18px; box-shadow:0 12px 35px rgba(16,65,88,.16); }
.st-key-auth-panel h2 { text-align:center; color:#0B2E34 !important; font-size:27px !important; margin:.1rem 0 .9rem !important; }
.st-key-auth-panel .auth-intro { text-align:center; color:#36545B; font-size:15px; margin:0 0 .1rem; }
.st-key-auth-panel [data-testid="stWidgetLabel"], .st-key-auth-panel [data-testid="stWidgetLabel"] p { color:#12343B !important; font-size:16px !important; font-weight:600 !important; }
.st-key-auth-panel [data-baseweb="input"] { background:#fff !important; border:1px solid #D6E4EC !important; border-radius:9px !important; }
.st-key-auth-panel [data-baseweb="input"] input { background:#fff !important; color:#12343B !important; -webkit-text-fill-color:#12343B !important; font-size:16px !important; }
.st-key-auth-panel [data-baseweb="input"] input::placeholder { color:#627D88 !important; -webkit-text-fill-color:#627D88 !important; opacity:1; }
.st-key-auth-panel [data-testid="stForm"] { border:0; padding:0; }
.st-key-login-actions div.stButton > button { color:#087FE5 !important; font-size:15px !important; }
.st-key-login-submit div.stButton > button { width:100%; min-height:2.8rem; background:#087FE5 !important; border:1px solid #087FE5 !important; border-radius:999px !important; color:#fff !important; font-size:16px !important; font-weight:700 !important; }
.st-key-login-submit div.stButton > button:hover { background:#066EC8 !important; border-color:#066EC8 !important; color:#fff !important; }
.st-key-auth-footer { display:block; text-align:center; margin-top:.8rem; }
.st-key-auth-footer .auth-footer-copy { display:block; color:#36545B; font-size:15px; margin-bottom:.55rem; }
.st-key-auth-footer div.stButton > button { width:100%; min-height:2.7rem; background:#fff !important; border:1px solid #1686E8 !important; border-radius:999px !important; color:#087FE5 !important; font-size:16px !important; font-weight:700 !important; }
.st-key-auth-footer div.stButton > button:hover { background:#EEF7FF !important; color:#066EC8 !important; }
body:has(.st-key-login-hero) [data-testid="stAppViewContainer"] { background:#E5F1F7; }
@media (max-width: 760px) {
  .st-key-entry-page { padding:0 !important; }
  .entry-brand { font-size:16px; }
  .st-key-entry-header div.stButton > button, .entry-nav-current { font-size:16px !important; }
  .st-key-entry-header { height:62px; min-height:62px; }
  .landing-reference-hero { height:calc(100vh - 62px); min-height:480px; background-position:center; }
  .landing-reference-title { font-size:38px !important; }
  .st-key-landing-hero [data-testid="stImage"] { height:58vh; min-height:420px; }
  .st-key-login-hero [data-testid="stImage"] { height:48vh; min-height:350px; }
  .water-hero-copy { padding:1.5rem; }
  .water-hero-title { font-size:38px !important; }
  .water-login-title { font-size:36px !important; }
  .water-hero-description, .water-login-subtitle { font-size:18px !important; }
  .st-key-landing-intro h2, .landing-intro-title { font-size:29px; }
  .auth-water-hero { height:44vh; min-height:300px; }
  .auth-water-copy h1 { font-size:36px !important; }
  .auth-water-copy p { font-size:18px; }
  .st-key-auth-panel { margin-top:-54px; padding:1.2rem; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_service():
    return DecisionService()


@st.cache_data(show_spinner=False)
def get_history():
    return load_dataset()


@st.cache_data(show_spinner="Preparing the AI explanation...")
def get_explanation(values):
    return get_service().explain(list(values))


def style_chart_text(fig, left_margin=24):
    """Apply readable, explicit typography to Streamlit Plotly charts."""
    fig.update_layout(
        font=dict(family="DM Sans, sans-serif", size=18, color="#12343B"),
        title_font=dict(family="Manrope, sans-serif", size=21, color="#0B2E34"),
        xaxis_title_font=dict(family="DM Sans, sans-serif", size=19, color="#0B2E34"),
        yaxis_title_font=dict(family="DM Sans, sans-serif", size=19, color="#0B2E34"),
        xaxis_tickfont=dict(family="DM Sans, sans-serif", size=18, color="#36545B"),
        yaxis_tickfont=dict(family="DM Sans, sans-serif", size=18, color="#36545B"),
        legend=dict(font=dict(family="DM Sans, sans-serif", size=18, color="#12343B"),
                    title_font=dict(family="DM Sans, sans-serif", size=18, color="#0B2E34")),
        hoverlabel=dict(font=dict(family="DM Sans, sans-serif", size=17, color="#12343B"),
                        bgcolor="#FFFFFF", bordercolor="#36545B"),
        annotationdefaults=dict(font=dict(family="DM Sans, sans-serif", size=18, color="#12343B")),
        margin=dict(l=left_margin),
    )
    return fig


def navigate(page):
    st.session_state["_pending_nav_page"] = page
    st.rerun()


def select_navigation_page(page):
    st.session_state["nav_page"] = page


def card(title, body, kicker=None):
    kicker_html = f'<div class="step">{kicker}</div>' if kicker else ""
    st.markdown(f'<div class="card">{kicker_html}<h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)


def set_entry_view(view):
    st.session_state["_entry_view"] = view
    st.session_state.pop("_entry_notice", None)
    st.session_state.pop("_entry_email", None)
    st.session_state.pop("_entry_password", None)
    st.session_state.pop("_signup_password", None)
    st.session_state.pop("_signup_confirm", None)


def _auth_request(method, path, **kwargs):
    base_url = os.environ.get("WQ_API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        return httpx.request(method, f"{base_url}{path}", timeout=20.0, **kwargs)
    except httpx.RequestError as exc:
        if base_url == "http://127.0.0.1:8000" and path.startswith("/auth/"):
            try:
                _start_local_auth_api()
                return httpx.request(method, f"{base_url}{path}", timeout=20.0, **kwargs)
            except Exception as start_error:
                raise RuntimeError(
                    "The local FastAPI authentication service could not start. "
                    "Install the project dependencies with `pip install -r requirements.txt`, then retry. "
                    f"Startup detail: {start_error}"
                ) from start_error
        raise RuntimeError(
            f"Cannot reach the authentication API at {base_url}. From the project folder, "
            "install dependencies with `pip install -r requirements.txt` if needed, then start it "
            "in another terminal with: `uvicorn backend.main:app --reload`."
        ) from exc


@st.cache_resource(show_spinner=False)
def _start_local_auth_api():
    """Start the existing FastAPI app locally when Streamlit auth needs it."""
    import threading
    import time
    import uvicorn

    from backend.main import app as fastapi_app

    server = uvicorn.Server(uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=8000,
        log_level="error",
        access_log=False,
    ))
    thread = threading.Thread(target=server.run, name="water-quality-auth-api", daemon=True)
    thread.start()
    for _ in range(80):
        if server.started:
            return server
        if not thread.is_alive():
            raise RuntimeError("The FastAPI server stopped during startup. Check that port 8000 is available.")
        time.sleep(0.25)
    server.should_exit = True
    raise RuntimeError("The FastAPI server did not become ready. Check that port 8000 is available.")


def _auth_error_message(payload, fallback):
    detail = payload.get("detail") if isinstance(payload, dict) else None
    return detail if isinstance(detail, str) else fallback


def attempt_signin():
    email = str(st.session_state.get("_entry_email", "")).strip()
    password = st.session_state.get("_entry_password", "")
    if not email or not password:
        st.session_state["_entry_notice"] = "Please complete all required fields."
    else:
        try:
            response = _auth_request("POST", "/auth/signin", json={"email_or_phone": email, "password": password})
            payload = response.json()
            if response.is_success:
                st.session_state["_auth_token"] = payload["access_token"]
                st.session_state["_auth_user"] = payload["user"]
                st.session_state["_entry_notice"] = ""
                st.session_state["_entry_view"] = "home"
                st.session_state["nav_page"] = "Home"
                st.session_state.pop("_auth_error", None)
            else:
                st.session_state["_entry_notice"] = _auth_error_message(payload, "Invalid email/phone number or password.")
        except RuntimeError as exc:
            st.session_state["_entry_notice"] = str(exc)
        except (ValueError, KeyError):
            st.session_state["_entry_notice"] = "The authentication service could not complete sign in. Please try again."
    st.session_state.pop("_entry_email", None)
    st.session_state.pop("_entry_password", None)


def attempt_signup():
    email = str(st.session_state.get("_signup_email", "")).strip()
    password = st.session_state.get("_signup_password", "")
    confirm = st.session_state.get("_signup_confirm", "")
    if not email or not password or not confirm:
        st.session_state["_entry_notice"] = "Please complete all required fields."
    else:
        try:
            response = _auth_request("POST", "/auth/signup", json={
                "email_or_phone": email, "password": password, "confirm_password": confirm,
            })
            payload = response.json()
            if response.is_success:
                st.session_state["_entry_view"] = "login"
                st.session_state["_entry_email"] = email
                st.session_state["_entry_notice"] = "Account created. Sign in with your new credentials."
            else:
                st.session_state["_entry_notice"] = _auth_error_message(payload, "Account creation failed. Check the details and try again.")
        except RuntimeError as exc:
            st.session_state["_entry_notice"] = str(exc)
        except ValueError:
            st.session_state["_entry_notice"] = "The authentication service could not create the account. Please try again."
    st.session_state.pop("_signup_password", None)
    st.session_state.pop("_signup_confirm", None)
    st.session_state.pop("_signup_email", None)


def attempt_logout():
    token = st.session_state.get("_auth_token")
    logout_confirmed = not token
    if token:
        try:
            response = _auth_request("POST", "/auth/logout", headers={"Authorization": f"Bearer {token}"})
            logout_confirmed = response.is_success or response.status_code == 401
        except RuntimeError:
            pass
    for key in ("_auth_token", "_auth_user", "_entry_email", "_entry_password", "_signup_email", "_signup_password", "_signup_confirm"):
        st.session_state.pop(key, None)
    st.session_state["_entry_view"] = "home"
    st.session_state["_entry_notice"] = (
        "You have been signed out."
        if logout_confirmed
        else "You have been signed out in this browser, but the API could not revoke the server session. It will expire automatically."
    )


def show_recovery_notice():
    st.session_state["_entry_notice"] = "Password reset is unavailable because this project has no email or phone delivery service."


def validate_session():
    token = st.session_state.get("_auth_token")
    if not token:
        return False
    try:
        response = _auth_request("GET", "/auth/me", headers={"Authorization": f"Bearer {token}"})
        if response.is_success:
            st.session_state["_auth_user"] = response.json()["user"]
            st.session_state.pop("_auth_error", None)
            return True
    except (RuntimeError, ValueError, KeyError):
        st.session_state["_auth_error"] = "The authentication service is unavailable. Sign in again after it is running."
        return False
    st.session_state.pop("_auth_token", None)
    st.session_state.pop("_auth_user", None)
    st.session_state["_auth_error"] = "Your session expired. Please sign in again."
    return False


def navigate_authenticated_home():
    st.session_state["_pending_nav_page"] = "Home"


def render_authenticated_header():
    user = st.session_state.get("_auth_user") or {}
    display_name = html.escape(str(user.get("display_name", "Account")))
    with st.container(key="authenticated-header"):
        home, who, logout = st.columns([1, 5, 1])
        with home:
            st.button("HOME", key="authenticated-home", on_click=navigate_authenticated_home)
        with who:
            st.markdown(f"<p style='text-align:center;font-weight:700;padding:.65rem 0'>👤 {display_name}</p>", unsafe_allow_html=True)
        with logout:
            st.button("LOGOUT", key="authenticated-logout", on_click=attempt_logout)


def show_entry_notice(message):
    st.session_state["_entry_notice"] = message
    st.session_state.pop("_entry_email", None)
    st.session_state.pop("_entry_password", None)


def render_entry_header(active):
    with st.container(key="entry-header"):
        home, login = st.columns(2)
        if active == "home":
            home.markdown("<div class='entry-nav-current'>HOME</div>", unsafe_allow_html=True)
        else:
            home.button("HOME", key="entry-nav-home", on_click=set_entry_view, args=("home",))
        if active in {"login", "signup"}:
            login.markdown("<div class='entry-nav-current entry-nav-login-current'>LOGIN</div>", unsafe_allow_html=True)
        else:
            login.button("LOGIN", key="entry-nav-login", on_click=set_entry_view, args=("login",))


def render_water_hero(key, eyebrow, title, description, login=False):
    with st.container(key=key):
        st.image(str(WATER_HERO_PATH), width="stretch")
        if login:
            copy = f'''<div class="water-hero-copy"><div class="water-hero-scrim"></div>
              <div class="water-hero-content"><div class="water-hero-eyebrow">{eyebrow}</div>
              <h1 class="water-login-title">{title}</h1>
              <p class="water-login-subtitle">{description}</p></div></div>'''
        else:
            copy = f'''<div class="water-hero-copy"><div class="water-hero-scrim"></div>
              <div class="water-hero-content"><div class="water-hero-eyebrow">{eyebrow}</div>
              <h1 class="water-hero-title">{title}</h1>
              <p class="water-hero-description">{description}</p></div></div>'''
        st.markdown(copy, unsafe_allow_html=True)


def render_water_image(key):
    with st.container(key=key):
        st.image(str(WATER_HERO_PATH), width="stretch")


def render_auth_hero(title, subtitle):
    image_data = base64.b64encode(WATER_HERO_PATH.read_bytes()).decode("ascii")
    with st.container(key="login-hero"):
        st.markdown(
            f'''<section class="auth-water-hero" style="background-image:url('data:image/png;base64,{image_data}')">
              <div class="auth-water-copy"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>
            </section>''',
            unsafe_allow_html=True,
        )


def page_landing():
    notice = st.session_state.pop("_entry_notice", None)
    if notice:
        st.info(notice)
    image_data = base64.b64encode(WATER_HERO_PATH.read_bytes()).decode("ascii")
    st.markdown(
        f'''<section class="landing-reference-hero" style="background-image:url('data:image/png;base64,{image_data}')">
          <h1 class="landing-reference-title">Water Quality Classification System</h1>
        </section>''',
        unsafe_allow_html=True,
    )


def page_login():
    render_auth_hero("Login", "Water Quality Classification")
    with st.container(key="auth-panel"):
        st.markdown("<p class='auth-intro'>If you have an account</p><h2>Sign in</h2>", unsafe_allow_html=True)
        st.text_input("Email or Phone Number", placeholder="Enter your email or phone number", key="_entry_email")
        st.text_input("Password", placeholder="Enter your password", type="password", key="_entry_password")
        with st.container(key="login-actions"):
            _, right = st.columns([1, 1])
            with right:
                st.button("Forgot Password?", key="entry-forgot-password", type="tertiary", on_click=show_recovery_notice)
        with st.container(key="login-submit"):
            st.button("Sign In", key="entry-sign-in", type="primary", on_click=attempt_signin)
        with st.container(key="auth-footer"):
            st.markdown("<span class='auth-footer-copy'>Don't have an account?</span>", unsafe_allow_html=True)
            st.button("Sign Up", key="entry-sign-up", type="tertiary", on_click=set_entry_view, args=("signup",))
        notice = st.session_state.get("_entry_notice")
        if notice:
            st.info(notice)


def page_signup():
    render_auth_hero("Create Account", "Water Quality Classification")
    with st.container(key="auth-panel"):
        st.markdown("<p class='auth-intro'>Create an account to access the water quality tools</p><h2>Sign Up</h2>", unsafe_allow_html=True)
        st.text_input("Email or Phone Number", placeholder="Enter your email or phone number", key="_signup_email")
        st.text_input("Password", placeholder="Use at least 12 characters", type="password", key="_signup_password")
        st.text_input("Confirm Password", placeholder="Enter your password again", type="password", key="_signup_confirm")
        with st.container(key="login-submit"):
            st.button("Create Account", key="entry-create-account", type="primary", on_click=attempt_signup)
        with st.container(key="auth-footer"):
            st.markdown("<span class='auth-footer-copy'>Already have an account?</span>", unsafe_allow_html=True)
            st.button("Sign In", key="entry-back-signin", type="tertiary", on_click=set_entry_view, args=("login",))
        notice = st.session_state.get("_entry_notice")
        if notice:
            st.info(notice)

def quality_card(label, caption="AI assessment"):
    icon, color, desc = QUALITY.get(label, ("•", "#49656a", "Classification returned by the model."))
    st.markdown(f'''<div class="result-card" style="background:{color}">
      <div class="result-label">{caption}</div><div class="result-class">{icon}&nbsp; {label}</div>
      <p class="result-copy">{desc}</p></div>''', unsafe_allow_html=True)


def current_result():
    return st.session_state.get("last_result"), st.session_state.get("last_values")


def reliability_status(result):
    level = result.get("uncertainty", {}).get("level", "high")
    if not result.get("trust", {}).get("allowed", False):
        return "NEEDS VERIFICATION", "The result needs additional review before using downstream suggestions. Laboratory confirmation is recommended."
    if level == "low":
        return "HIGH RELIABILITY", "The prediction is relatively stable for this sample within the evaluated data range."
    return "MODERATE RELIABILITY", "The prediction has some uncertainty. Review the prediction set and consider laboratory confirmation."


def render_probabilities(result, key="class-support"):
    probs = result.get("probabilities", {})
    labels = list(probs)
    fig = go.Figure(go.Bar(
        x=[probs[k] * 100 for k in labels], y=labels, orientation="h",
        marker_color=[QUALITY[k][1] for k in labels],
        text=[f"{probs[k]*100:.1f}%" for k in labels], textposition="auto",
        insidetextfont=dict(color="#FFFFFF", size=17), outsidetextfont=dict(color="#12343B", size=17),
        hovertemplate="%{y}: %{x:.1f}% calibrated model support<extra></extra>",
    ))
    fig.update_layout(height=340, margin=dict(l=4,r=18,t=12,b=52), xaxis_title="Calibrated model support (%)", yaxis_title=None,
                      xaxis=dict(range=[0,100],showgrid=True,gridcolor="#e8efec"), yaxis=dict(autorange="reversed"),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#315057"))
    style_chart_text(fig, left_margin=110)
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar":False})


def render_sensitivity_chart(impacts):
    labels = [LABELS[key][0] for key in impacts]
    fig = go.Figure(go.Bar(
        x=list(impacts.values()), y=labels, orientation="h", marker_color="#168c83",
        hovertemplate="%{y}<br>Model sensitivity: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        height=500, xaxis_title="One-feature sensitivity (magnitude)", yaxis=dict(autorange="reversed"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="#e8efec"),
    )
    style_chart_text(fig, left_margin=300)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})


def render_reliability(result):
    title, text = reliability_status(result)
    st.markdown(f'<div class="status-pill">{title}</div><p class="muted" style="margin-top:.55rem">{text}</p>', unsafe_allow_html=True)
    unc = result.get("uncertainty", {})
    st.caption(f"Prediction set: {', '.join(result.get('prediction_set', [])) or 'No class met the set threshold'}")
    if result.get("trust", {}).get("reasons"):
        for reason in result["trust"]["reasons"]:
            st.warning(reason, icon="⚠️")
    if result.get("range_warnings"):
        st.warning("Some values are outside the observed training ranges. The prediction may be unreliable.")
        for warning in result["range_warnings"]: st.caption(warning)


def friendly_explanation(result, values):
    explanation = get_explanation(tuple(float(v) for v in values))
    if "local_shap_values" in explanation:
        items = explanation["local_shap_values"]
        rows = []
        for key, value in items.items():
            label, unit, _ = LABELS[key]
            rows.append({"Parameter": label, "Model influence": value,
                         "Interpretation": "Increased support for this class" if value > 0 else "Reduced support for this class"})
        frame = pd.DataFrame(rows).sort_values("Model influence", key=lambda s: s.abs(), ascending=True)
        colors = ["#168c83" if x >= 0 else "#c45136" for x in frame["Model influence"]]
        fig = go.Figure(go.Bar(x=frame["Model influence"], y=frame["Parameter"], orientation="h", marker_color=colors,
                               hovertemplate="%{y}<br>SHAP contribution: %{x:.4f}<extra></extra>"))
        fig.update_layout(height=500, margin=dict(l=5,r=18,t=15,b=68), xaxis_title="Contribution to predicted-class output<br>(model scale)",
                          paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#315057"),
                          xaxis=dict(zeroline=True,zerolinecolor="#78918e",gridcolor="#e8efec"))
        style_chart_text(fig, left_margin=300)
        st.plotly_chart(fig, width="stretch", key="local-explanation-chart", config={"displayModeBar":False})
        st.caption("Positive values support the predicted class and negative values reduce its support. SHAP describes model behavior; it does not establish cause.")
    else:
        impacts = explanation.get("importance", {})
        if impacts:
            render_sensitivity_chart(impacts)
            st.caption("SHAP was unavailable for this explanation. The chart shows one-feature perturbation sensitivity; direction is not estimated.")
        else:
            st.info("An explanation is not available for this sample. The classification is still shown.")
    return explanation


def friendly_value(key, value):
    return f"{float(value):,.3g} {LABELS[key][1]}"


def parameter_status(svc, key, value):
    col = FEATURES.index(key)
    reference = svc.reference_raw[:, col]
    p05, p95 = np.quantile(reference, [.05, .95])
    if key == "DO":
        if value < p05: return "Low relative to reference", "Lower dissolved oxygen can be associated with oxygen depletion."
        if value > p95: return "High relative to reference", "Higher dissolved oxygen than most training observations."
    elif value > p95:
        return "Elevated relative to reference", "This measurement is above the 95th percentile of the model training samples."
    elif key == "pH" and value < p05:
        return "Low relative to reference", "A low pH may indicate acidic conditions and should be confirmed."
    elif key == "pH" and value > p95:
        return "High relative to reference", "A high pH may indicate alkaline conditions and should be confirmed."
    return "Within common reference range", "The measurement falls between the 5th and 95th percentiles of training observations."


def show_sample_parameters(values):
    cols = st.columns(4)
    for i, key in enumerate(FEATURES):
        label, unit, _ = LABELS[key]
        cols[i % 4].markdown(f'<div class="param-card"><span class="muted">{label}</span><div class="param-value">{float(values[i]):,.3g}</div><span class="muted">{unit}</span></div>', unsafe_allow_html=True)


def run_prediction(values):
    try:
        signature=tuple(float(v) for v in values)
        if st.session_state.get("_whatif_base_signature")!=signature:
            for key in FEATURES: st.session_state.pop(f"whatif_{key}",None)
            st.session_state["_whatif_base_signature"]=signature
        result = get_service().predict(values)
        st.session_state["last_result"] = result
        st.session_state["last_values"] = [float(v) for v in values]
        st.session_state.pop("last_error", None)
        return result
    except Exception as exc:
        st.session_state["last_error"] = str(exc)
        return None


def page_home():
    render_water_image("landing-hero")
    left, right = st.columns([1,1], gap="large")
    with left:
        if st.button("Analyze Water Quality", type="primary", width="stretch"): navigate("Analyze Water")
    with right:
        if st.button("Explore How It Works", width="stretch"): navigate("About the System")
    st.markdown("<div class='section-kicker'>A clear path from measurements to decisions</div><h2>How it works</h2>", unsafe_allow_html=True)
    steps = [
        ("01 · ENTER DATA", "Add the eight measured water parameters."),
        ("02 · PREDICT", "The trained AI evaluates the sample."),
        ("03 · EXPLAIN", "Review which measurements influenced the result."),
        ("04 · IDENTIFY", "See probable concerns from transparent rules."),
        ("05 · SIMULATE", "Try a model-derived what-if scenario."),
        ("06 · ACT", "Review practical next steps and verification needs."),
    ]
    cols = st.columns(3)
    for i, (title, body) in enumerate(steps):
        with cols[i % 3]: card(title, body)
    st.markdown("<div class='section-kicker'>Built around the user journey</div><h2>What you can do</h2>", unsafe_allow_html=True)
    capabilities = [
        ("Water quality assessment", "Five-class prediction with calibrated model support."),
        ("Understand the result", "Local SHAP explanation with direction where available."),
        ("Explore possible concerns", "Qualitative, evidence-linked pollution hypotheses."),
        ("Test a scenario", "Change sample measurements and compare before and after."),
        ("Check reliability", "See uncertainty, prediction set, and out-of-range warnings."),
        ("Review possible actions", "Suggestions are gated by the trust checks."),
    ]
    cols = st.columns(3)
    for i, (title, body) in enumerate(capabilities):
        with cols[i % 3]: card(title, body)
    st.markdown("<div class='section-kicker'>Try a guided example</div><h2>Sample water analysis</h2>", unsafe_allow_html=True)
    st.write("Load a demonstration sample with elevated pollution indicators, then explore the prediction and its explanation.")
    if st.button("Try a Sample Analysis", type="primary"):
        for key, value in DEFAULTS.items(): st.session_state[f"input_{key}"] = value
        result = run_prediction([DEFAULTS[k] for k in FEATURES])
        if result: navigate("Analyze Water")
        else: st.error("The AI analysis could not run. Check that model artifacts are available.")
    st.markdown("<div class='notice' style='margin-top:1.5rem'>AI decision support only. It does not replace laboratory testing, regulatory assessment, or professional environmental engineering judgment.</div>", unsafe_allow_html=True)


def parameter_input(key, container, svc):
    label, unit, help_text = LABELS[key]
    key_name = f"input_{key}"
    if key_name not in st.session_state:
        observed = svc.ranges[key]
        st.session_state[key_name] = float(np.clip(DEFAULTS[key], observed[0], observed[1]))
    maximum = 60.0 if key == "Temperature" else 30.0 if key == "DO" else 14.0 if key == "pH" else None
    value = container.number_input(f"{label} ({unit})", min_value=0.0, max_value=maximum, key=key_name,
                                   help=help_text, format="%.4f", step=0.1 if key in ("DO", "pH") else 1.0)
    return float(value)


def page_analyze():
    st.markdown("<div class='section-kicker'>Start with a sample</div><h1>Analyze Water Quality</h1>", unsafe_allow_html=True)
    st.write("Enter the measured values. The AI will classify the sample and show reliability information.")
    try: svc = get_service()
    except Exception:
        st.error("The AI model could not be loaded. Check that training artifacts are available under `artifacts/`.")
        return
    with st.form("sample_analysis"):
        st.markdown("### Basic Water Conditions")
        basic = st.columns(4)
        basic_values = {k:parameter_input(k,basic[i],svc) for i,k in enumerate(FEATURES[:4])}
        st.markdown("### Pollution Indicators")
        indicators = st.columns(4)
        pollution_values = {k:parameter_input(k,indicators[i],svc) for i,k in enumerate(FEATURES[4:])}
        submitted = st.form_submit_button("Analyze Water", type="primary")
    if submitted:
        values = [*basic_values.values(), *pollution_values.values()]
        result = run_prediction(values)
        if result: st.success("Analysis complete. Your result and next steps are below.")
        elif st.session_state.get("last_error"):
            st.error("Please check that each measurement is a finite, nonnegative number and within the physical input range.")
    result, values = current_result()
    if result and values:
        st.divider()
        a,b = st.columns([1.15,.85], gap="large")
        with a:
            quality_card(result["predicted_class"], "AI water quality result")
            st.markdown(f"**AI assessment:** The analyzed sample is classified as **{result['predicted_class']}**.")
            st.caption("Class support is calibrated on held-out data; it is not a guarantee of environmental state.")
            if st.button("View AI Explanation", key="view_explanation_from_result"): navigate("AI Explanation")
        with b:
            st.markdown("### AI Reliability")
            render_reliability(result)
        with st.expander("See calibrated model support by class"):
            render_probabilities(result,key="sample-class-support")
        if result.get("near_boundary_alert",{}).get("risk") in ("high","moderate"):
            st.info(f"Near-boundary alert: this sample is close to **{result['near_boundary_alert'].get('nearby_class','another class')}**. Consider laboratory confirmation.")
        if result.get("trust",{}).get("allowed"):
            hypotheses = pollution_hypotheses(values)
            recs = recommendations(result,hypotheses)
            with st.expander("Decision-support summary", expanded=True):
                st.markdown("**Possible pollution drivers**")
                st.write(", ".join(h["name"] for h in hypotheses) if hypotheses else "No configured pollution pattern was identified for this sample.")
                st.markdown("**Possible next steps**")
                for action in recs.get("recommendations",[]): st.markdown(f"- {action}")
        else:
            st.markdown("<div class='notice'><strong>Verification recommended.</strong> AI-derived pollution insights and action suggestions are held until the trust checks pass.</div>",unsafe_allow_html=True)


def page_explanation():
    st.markdown("<div class='section-kicker'>Understand the result</div><h1>Why did the AI make this prediction?</h1>",unsafe_allow_html=True)
    result, values = current_result()
    if not result:
        st.info("Analyze a sample first to see its explanation.")
        if st.button("Go to Analyze Water"): navigate("Analyze Water")
        return
    quality_card(result["predicted_class"],"The model predicted")
    try:
        explanation = get_explanation(tuple(float(v) for v in values))
    except Exception:
        st.warning("The explanation service is temporarily unavailable. The prediction remains available for review.")
        return
    st.markdown("### Which parameters matter most for this result?")
    if "local_shap_values" in explanation:
        entries = sorted(explanation["local_shap_values"].items(),key=lambda z:abs(z[1]),reverse=True)
        for key, amount in entries[:4]:
            label,unit,_=LABELS[key]
            influence="increased" if amount>0 else "reduced"
            strength="Strong" if abs(amount)>=np.quantile([abs(x[1]) for x in entries],.65) else "Moderate"
            st.markdown(f"**{label}** · {friendly_value(key,values[FEATURES.index(key)])}  \n{strength} model influence; this measurement {influence} support for **{result['predicted_class']}**.")
        chart=go.Figure(go.Bar(x=[v for _,v in entries],y=[LABELS[k][0] for k,_ in entries],orientation="h",
            marker_color=["#168c83" if v>=0 else "#c45136" for _,v in entries],
            hovertemplate="%{y}<br>Contribution: %{x:.4f}<extra></extra>"))
        chart.update_layout(height=500,margin=dict(l=0,r=18,t=15,b=68),xaxis_title="Contribution to predicted-class output<br>(model scale)",
            yaxis=dict(autorange="reversed"),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        style_chart_text(chart, left_margin=300)
        st.plotly_chart(chart,width="stretch",key="explanation-influence-chart",config={"displayModeBar":False})
        st.caption("These values explain model behavior, not cause-and-effect. Positive and negative directions refer to support for the predicted class.")
    else:
        st.info("SHAP is unavailable; showing a clearly labeled one-feature sensitivity fallback.")
        impacts=explanation.get("importance",{})
        if impacts: render_sensitivity_chart(impacts)
        st.caption("The fallback shows sensitivity magnitude and does not estimate influence direction.")
    st.markdown("### Sample measurements")
    show_sample_parameters(values)
    if result.get("trust",{}).get("reasons"):
        st.markdown("### Reliability context")
        render_reliability(result)


def page_pollution():
    st.markdown("<div class='section-kicker'>Possible concerns</div><h1>Probable Pollution Drivers</h1>",unsafe_allow_html=True)
    result,values=current_result()
    if not result:
        st.info("Analyze a sample to see evidence-linked pollution insights.")
        if st.button("Analyze a sample"): navigate("Analyze Water")
        return
    if not result["trust"]["allowed"]:
        st.warning("Verification is recommended. The system is not generating downstream pollution hypotheses for this sample.")
        render_reliability(result);return
    hypotheses=pollution_hypotheses(values)
    st.write("The following are qualitative, rule-based hypotheses. They do not identify a definitive pollution source.")
    related={"organic_load":["BOD","DO"],"microbial":["Fecal_Coliform","Total_Coliform"],"nutrients":["Nitrate"],"dissolved_ions":["Conductivity"],"low_oxygen":["DO"],"ph_shift":["pH"]}
    if not hypotheses: st.success("No configured probable-driver pattern was triggered by this sample.")
    for h in hypotheses:
        st.markdown(f"<div class='card'><div class='step'>PROBABLE · RULE-BASED INTERPRETATION</div><h3>{h['name']}</h3><p>{h['interpretation']}</p></div>",unsafe_allow_html=True)
        cols=st.columns(len(related.get(h["id"],[])) or 1)
        for col,key in zip(cols,related.get(h["id"],[])):
            label,unit,_=LABELS[key];status,why=parameter_status(get_service(),key,values[FEATURES.index(key)])
            with col:
                st.markdown(f"**{label}** · {friendly_value(key,values[FEATURES.index(key)])}")
                st.caption(status);st.caption(why)
        st.markdown(f"**Evidence:** {h['evidence']}  \n**Limitation:** {h['limitation']}")
        st.markdown("---")
    st.caption("Reference comparisons use the 5th and 95th percentiles of the model fitting samples. They are descriptive, not regulatory limits.")


def page_recommendations():
    st.markdown("<div class='section-kicker'>Practical next steps</div><h1>Recommended Actions</h1>",unsafe_allow_html=True)
    result,values=current_result()
    if not result:
        st.info("Analyze a sample to receive evidence-gated suggestions.")
        if st.button("Analyze a sample"): navigate("Analyze Water")
        return
    if not result["trust"]["allowed"]:
        st.warning("Verification is recommended before action suggestions are shown.")
        render_reliability(result);return
    hypotheses=pollution_hypotheses(values);recs=recommendations(result,hypotheses)
    if not recs.get("recommendations"):
        st.info("No configured actions were triggered for this sample.");return
    if hypotheses:
        for h in hypotheses:
            st.markdown(f"<div class='card'><div class='step'>POSSIBLE CONCERN</div><h3>{h['name']}</h3><p>{h['evidence']}</p><p><strong>Why it matters:</strong> {h['interpretation']}</p><p><strong>Possible action:</strong> {'; '.join(h['actions'])}</p></div>",unsafe_allow_html=True)
            st.write("")
    st.markdown("### General actions for this classification")
    for action in recs.get("recommendations",[]): st.markdown(f"- {action}")
    st.caption(recs.get("disclaimer","Suggestions support investigation only; they are not professional treatment plans."))


def page_what_if():
    st.markdown("<div class='section-kicker'>Explore a scenario</div><h1>Water Quality What-If Simulator</h1>",unsafe_allow_html=True)
    st.write("Adjust measurements to see how the model prediction changes. These are model-derived scenarios, not guaranteed treatment effects.")
    result,base=current_result()
    if base is None:
        base=[DEFAULTS[k] for k in FEATURES]
        st.info("No analyzed sample yet. A demonstration sample is loaded as the starting point.")
    try: svc=get_service()
    except Exception:
        st.error("The model is unavailable. Check the artifacts folder.");return
    with st.form("what_if_form"):
        a,b=st.columns(2)
        st.markdown("#### Basic water conditions")
        scenario={}
        for i,key in enumerate(FEATURES):
            container=a if i<4 else b
            if i==4: st.markdown("#### Pollution indicators")
            label,unit,help_text=LABELS[key]
            maximum=60. if key=="Temperature" else 30. if key=="DO" else 14. if key=="pH" else None
            scenario[key]=float(container.number_input(f"{label} ({unit})",min_value=0.,max_value=maximum,value=float(base[i]),key=f"whatif_{key}",help=help_text,format="%.4f",step=.1 if key in ("DO","pH") else 1.))
        submitted=st.form_submit_button("Simulate Scenario",type="primary")
    if submitted:
        values=[scenario[k] for k in FEATURES]
        try:
            before=svc.predict(base);after=svc.predict(values)
            st.session_state["whatif_before"]={"result":before,"values":list(base)}
            st.session_state["whatif_after"]={"result":after,"values":values}
        except Exception:
            st.error("One or more values are invalid. Check the physical ranges and try again.")
    before=st.session_state.get("whatif_before");after=st.session_state.get("whatif_after")
    if before and after:
        st.markdown("### Before and after")
        c1,c2,c3=st.columns([1,0.22,1])
        with c1: quality_card(before["result"]["predicted_class"],"Current water");render_reliability(before["result"])
        with c2: st.markdown("<div class='flow-arrow'>→</div>",unsafe_allow_html=True)
        with c3: quality_card(after["result"]["predicted_class"],"Simulated scenario");render_reliability(after["result"])
        changed=[]
        for i,key in enumerate(FEATURES):
            old,new=before["values"][i],after["values"][i]
            if not np.isclose(old,new): changed.append({"Parameter":LABELS[key][0],"Current":friendly_value(key,old),"Scenario":friendly_value(key,new),"Change":friendly_value(key,new-old)})
        if changed: st.dataframe(pd.DataFrame(changed),hide_index=True,width="stretch")
        else: st.info("No measurements changed; the model received the same sample.")
        st.markdown("### Class support comparison")
        left,right=st.columns(2)
        with left: st.markdown("**Current sample**");render_probabilities(before["result"],key="whatif-current-support")
        with right: st.markdown("**Simulated scenario**");render_probabilities(after["result"],key="whatif-simulated-support")
        if before["result"]["predicted_class"]==after["result"]["predicted_class"]:
            st.info(f"Prediction remained **{after['result']['predicted_class']}** for this scenario.")
        else:
            st.success(f"Prediction changed: **{before['result']['predicted_class']} → {after['result']['predicted_class']}**.")
        st.caption("The simulator changes model inputs only. It does not predict causal treatment effects or guarantee real-world improvement.")
    if base is not None:
        with st.expander("Find a constrained model-derived scenario"):
            st.write("Searches observed-range parameter values while keeping Temperature fixed and limiting how many measurements change.")
            target=st.selectbox("Scenario target class",CLASSES,key="counterfactual_target")
            maximum_changes=st.slider("Maximum changed measurements",1,3,2,key="counterfactual_max_changes")
            if st.button("Find possible scenario",key="find_counterfactual"):
                current=svc.predict(base)
                if not current["trust"]["allowed"]:
                    st.warning("Verification is recommended before scenario search.")
                else:
                    try:
                        from src.counterfactual import counterfactual
                        scenario=counterfactual(svc,base,target,maximum_changes)
                        if scenario["found"] and scenario["suggestion"]:
                            st.success(f"Found an in-distribution model scenario for {scenario['target_class']}.")
                            changes=[]
                            for i,key in enumerate(FEATURES):
                                old,new=base[i],scenario["suggestion"]["values"][i]
                                if not np.isclose(old,new): changes.append({"Parameter":LABELS[key][0],"Current":friendly_value(key,old),"Suggested scenario":friendly_value(key,new)})
                            if changes: st.dataframe(pd.DataFrame(changes),hide_index=True,width="stretch")
                            st.caption(f"Scenario distance cost: {scenario['suggestion']['distance_cost']:.3f}. {scenario['constraint']}")
                        else: st.info("No scenario meeting the constraints was found. Try a neighboring target class.")
                    except Exception:
                        st.warning("Scenario search could not complete for these input values.")


def page_quick_screen():
    st.markdown("<div class='section-kicker'>Preliminary assessment</div><h1>Quick Screening Mode</h1>",unsafe_allow_html=True)
    st.write("Use four commonly measurable parameters for a rapid preliminary screening.")
    st.markdown("<div class='notice'>This is a screening result. It does not replace full water-quality testing or laboratory confirmation.</div>",unsafe_allow_html=True)
    try:
        from src.partial import PartialSensorService
        @st.cache_resource(show_spinner=False)
        def get_partial_service(): return PartialSensorService()
        screen=get_partial_service()
    except Exception:
        st.error("Quick Screening is not ready. Generate the screening model with `python scripts/experiments.py`.");return
    cols=st.columns(4);values={}
    default_screen={"Temperature":27.,"DO":6.5,"pH":7.2,"Conductivity":250.}
    for i,key in enumerate(PARTIAL_FEATURES):
        label,unit,help_text=LABELS[key]
        values[key]=cols[i].number_input(f"{label} ({unit})",min_value=0.,max_value=60. if key=="Temperature" else 30. if key=="DO" else 14. if key=="pH" else None,value=default_screen[key],key=f"quick_{key}",help=help_text,format="%.4f")
    if st.button("Run Quick Screening",type="primary"):
        try: st.session_state["quick_result"]=screen.predict([values[k] for k in PARTIAL_FEATURES])
        except Exception: st.error("Check that the screening measurements are valid and try again.")
    result=st.session_state.get("quick_result")
    if result:
        st.markdown("### Quick Screening Result");quality_card(result["predicted_class"],"Preliminary AI screening")
        st.markdown("**AI Reliability**");
        level=result["uncertainty"]["level"]
        st.markdown(f'<div class="status-pill">{"NEEDS VERIFICATION" if not result["trust"]["allowed"] else "MODERATE RELIABILITY" if level=="moderate" else "HIGH RELIABILITY"}</div>',unsafe_allow_html=True)
        st.caption(f"Prediction set: {', '.join(result['prediction_set']) or 'No class met the set threshold'}. Screening uncertainty is {level}.")
        for reason in result["trust"].get("reasons",[]): st.caption(f"Review note: {reason}")
        render_probabilities(result,key="quick-screen-support")
        st.caption(result["limitations"])


def clean_location(value):
    text=str(value).strip()
    return "Location information unavailable" if not text or text.upper() in ("NAN","NONE","N/A") else text


def page_history():
    st.markdown("<div class='section-kicker'>Explore previous observations</div><h1>Historical Water Samples</h1>",unsafe_allow_html=True)
    try: data=get_history()
    except Exception:
        st.error("Historical samples are unavailable. Check the dataset file in the project folder.");return
    labels=[];row_lookup={}
    for idx,row in data.iterrows():
        station=str(row["STATION CODE"])
        station_label="" if station.upper()=="NAN" else f" · Station {station}"
        label=f"{int(row['Year'])} · {clean_location(row['LOCATIONS'])}{station_label}"
        labels.append(label);row_lookup[label]=idx
    chosen=st.selectbox("Choose a historical sample",labels)
    row=data.loc[row_lookup[chosen]]
    st.markdown(f"**Location:** {clean_location(row['LOCATIONS'])}  \n**Year:** {int(row['Year'])}")
    if not str(row["STATE"]).strip() or str(row["STATE"]).upper()=="NAN": st.caption("State information unavailable")
    else: st.caption(f"State: {row['STATE']}")
    vals=[float(row[k]) for k in FEATURES];show_sample_parameters(vals)
    if st.button("Run this sample through the AI",type="primary"):
        result=run_prediction(vals)
        if result: st.success(f"Historical sample classified as {result['predicted_class']}.")
        navigate("Analyze Water")
    existing,_=current_result()
    if existing:
        st.markdown("### Previous AI result")
        quality_card(existing["predicted_class"],"Latest assessment")
        if st.button("See its explanation"): navigate("AI Explanation")


def page_about():
    st.markdown("<div class='section-kicker'>Transparent by design</div><h1>About the System</h1>",unsafe_allow_html=True)
    st.write("An explainable AI-based water-quality assessment and decision-support prototype. The main workflow is designed for sample entry, prediction, explanation, possible concerns, and practical next steps.")
    with st.expander("How the AI works"):
        st.markdown("**WQ-DeepMLP** learns nonlinear patterns from eight measured parameters. **WQ-AttNet** adds a learned feature-weighting layer. The app uses the model selected by station-grouped evaluation. Attention weights are treated as model internals, not explanations on their own.")
        st.markdown("Measurements are transformed using log1p for nitrate and coliform counts, then scaled with parameters learned from training data.")
    with st.expander("Explainable AI"):
        st.markdown("SHAP estimates how input measurements influence model output for a sample. Positive contributions support the predicted class; negative contributions reduce that support. This explains the model, not environmental causality.")
    with st.expander("Water-quality classes"):
        rules=load_rules()
        for item in rules["thresholds"]:
            upper=item["upper"]
            bound="300+" if not np.isfinite(upper) else f"WQI < {upper:g}"
            st.markdown(f"- **{item['class']}** — {bound}")
        st.caption("These labels are derived from WQI. They are not independently observed ground-truth pollution labels.")
    with st.expander("Data and model performance"):
        try:
            data=get_history();summary=dataset_summary(data);selection=__import__("json").loads((ARTIFACT_DIR/"selected.json").read_text(encoding="utf-8"))
            a,b,c=st.columns(3);a.metric("Historical samples",f"{summary['rows']:,}");b.metric("Model inputs",len(FEATURES));c.metric("Coverage",f"{summary['year_min']}–{summary['year_max']}")
            st.markdown(f"Selected model: **{selection['model']}** (selected using station-grouped evaluation).")
            metrics=__import__("json").loads((ARTIFACT_DIR/"metrics.json").read_text(encoding="utf-8"))
            with st.expander("Technical model comparison"):
                for name,entry in metrics.items():
                    st.markdown(f"**{name}** · Accuracy {entry['accuracy']:.3f} · Weighted F1 {entry['weighted_f1']:.3f} · Macro F1 {entry['macro_f1']:.3f} · ECE {entry['expected_calibration_error']:.3f}")
                paired=__import__("json").loads((ARTIFACT_DIR/"paired_comparison.json").read_text(encoding="utf-8"))
                st.caption("Paired holdout weighted-F1 difference, AttNet minus DeepMLP: " + f"{paired['weighted_f1_difference_attnet_minus_deepmlp']:.3f}; bootstrap 95% interval " + str([round(v,3) for v in paired["paired_bootstrap_95pct_ci_weighted_f1_difference"]]) + ".")
        except Exception:
            st.info("Dataset summary or model comparison artifacts are unavailable.")
    with st.expander("Reliability and verification"):
        st.markdown("Model support values are calibrated on a held-out calibration subset; they are not true probabilities of environmental state. Conformal prediction sets depend on exchangeability assumptions. Station, location, or time shifts can reduce reliability. The trust gate also checks explanation stability and whether inputs are outside the training distribution.")
    with st.expander("Limitations and responsible use"):
        st.markdown("""
- The five categories are deterministic WQI-derived labels, not independent ground truth.
- The source dataset does not include all formula constants needed to reconstruct numerical WQI contributions.
- Pollution insights are qualitative rule-based hypotheses and do not establish a source.
- What-if results show model decision-boundary behavior, not causal treatment effects.
- Suggested actions support investigation; they are not engineering plans or regulatory assessments.
- The dataset contains 1,577 historical samples from 2003–2014 and may not represent all water bodies or current conditions.
- Quick Screening uses four inputs only and is preliminary.
- Historical replay is not real-time sensor monitoring.
- Laboratory testing and professional environmental judgment remain necessary for consequential decisions.
""")
    st.caption("AI decision support only — not a substitute for laboratory testing or professional environmental assessment.")


if not validate_session():
    entry_view = st.session_state.get("_entry_view", "home")
    if st.session_state.get("_auth_error"):
        st.warning(st.session_state.pop("_auth_error"))
    with st.container(key="entry-page"):
        render_entry_header(entry_view)
        if entry_view == "login":
            page_login()
        elif entry_view == "signup":
            page_signup()
        else:
            page_landing()
    st.stop()


render_authenticated_header()

with st.sidebar:
    st.markdown("<div class='sidebar-brand'><span class='sidebar-brand-mark'>💧</span><span class='sidebar-brand-title'>Water Quality<br>Classification System</span></div>", unsafe_allow_html=True)
    if "nav_page" not in st.session_state: st.session_state["nav_page"]="Home"
    if "_pending_nav_page" in st.session_state:
        st.session_state["nav_page"]=st.session_state.pop("_pending_nav_page")
    selected_page = st.session_state["nav_page"]
    for page in NAV_ITEMS:
        slug = page.lower().replace(" ", "-")
        active_suffix = "-active" if page == selected_page else ""
        with st.container(key=f"sidebar-nav-{slug}{active_suffix}"):
            icon_column, label_column = st.columns([.22, 1], gap="small", vertical_alignment="center")
            with icon_column:
                st.markdown(
                    f"<div class='sidebar-nav-icon'><svg viewBox='0 0 24 24' aria-hidden='true'>{NAV_ICONS[page]}</svg></div>",
                    unsafe_allow_html=True,
                )
            with label_column:
                st.button(
                    page, key=f"sidebar-nav-button-{slug}",
                    on_click=select_navigation_page, args=(page,),
                )
    st.markdown("<div style='height:1rem'></div>",unsafe_allow_html=True)
    latest,_=current_result()
    if latest:
        st.markdown(f"<div class='status-pill'>Latest: {latest['predicted_class']}</div>",unsafe_allow_html=True)

if selected_page=="Home": page_home()
elif selected_page=="Analyze Water": page_analyze()
elif selected_page=="AI Explanation": page_explanation()
elif selected_page=="Pollution Insights": page_pollution()
elif selected_page=="What-If Simulator": page_what_if()
elif selected_page=="Recommendations": page_recommendations()
elif selected_page=="Quick Screening": page_quick_screen()
elif selected_page=="Historical Samples": page_history()
elif selected_page=="About the System": page_about()
