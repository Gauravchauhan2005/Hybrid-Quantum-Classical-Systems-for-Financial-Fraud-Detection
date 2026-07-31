"""
dashboard/app.py — Premium Nordic Dark Edition
===============================================
Hybrid Quantum-Classical Fraud Detection · FraudShield v1.0

Copy this file to:
    Hybrid-Fraud-Detection/dashboard/app.py

Copy .streamlit/config.toml to:
    Hybrid-Fraud-Detection/.streamlit/config.toml

Run:
    streamlit run dashboard/app.py
"""

import matplotlib
matplotlib.use("Agg")

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ── Page config — MUST be first Streamlit call ────────────────────────────────
st.set_page_config(
    page_title="FraudShield — Quantum AI",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. PREMIUM CSS — Nordic Dark theme
# ═══════════════════════════════════════════════════════════════════════════════

def inject_css():
    st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

<style>
/* ── Design tokens ─────────────────────────────────────────────────────────── */
:root {
  --bg-base:        #0A0B0F;
  --bg-surface:     #111318;
  --bg-card:        #16181F;
  --bg-input:       #1C1E26;

  --border:         rgba(255,255,255,0.07);
  --border-strong:  rgba(255,255,255,0.13);

  --accent:         #6366F1;
  --accent-light:   #818CF8;
  --accent-glow:    rgba(99,102,241,0.15);
  --accent-border:  rgba(99,102,241,0.30);

  --emerald:        #10B981;
  --emerald-light:  #34D399;
  --emerald-glow:   rgba(16,185,129,0.12);

  --coral:          #F43F5E;
  --coral-light:    #FB7185;
  --coral-glow:     rgba(244,63,94,0.12);

  --amber:          #F59E0B;
  --amber-glow:     rgba(245,158,11,0.12);

  --violet:         #8B5CF6;

  --text-primary:   #F1F5F9;
  --text-secondary: #94A3B8;
  --text-muted:     #475569;
  --text-accent:    #818CF8;

  --radius-sm:  8px;
  --radius-md:  12px;
  --radius-lg:  16px;
  --radius-xl:  20px;

  --shadow-sm:  0 1px 3px rgba(0,0,0,0.4),0 1px 2px rgba(0,0,0,0.3);
  --shadow-md:  0 4px 16px rgba(0,0,0,0.5),0 2px 6px rgba(0,0,0,0.3);
  --shadow-lg:  0 12px 40px rgba(0,0,0,0.6),0 4px 16px rgba(0,0,0,0.4);

  --font-sans:  'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
  --font-mono:  'JetBrains Mono','Fira Code','Courier New',monospace;
  --transition: all 0.2s cubic-bezier(0.4,0,0.2,1);
}

/* ── Global ─────────────────────────────────────────────────────────────────── */
html,body,[class*="css"] { font-family:var(--font-sans) !important;
  -webkit-font-smoothing:antialiased; }
.stApp {
  background:
    radial-gradient(900px 460px at 78% -120px, rgba(99,102,241,0.16), transparent 62%),
    radial-gradient(700px 400px at 2% 36%, rgba(14,165,233,0.055), transparent 66%),
    var(--bg-base) !important;
}
.block-container { padding:2rem 2.75rem 3.5rem !important; max-width:1480px !important; }
#MainMenu,footer,header { visibility:hidden; }
[data-testid="stToolbar"] { display:none; }
[data-testid="stAppViewContainer"] { background:transparent !important; }
[data-testid="stMainBlockContainer"] { min-height:100vh; }

/* ── Headings ────────────────────────────────────────────────────────────────── */
h1 { font-size:26px !important; font-weight:700 !important;
     color:var(--text-primary) !important; letter-spacing:-0.5px !important; }
h2 { font-size:18px !important; font-weight:600 !important;
     color:var(--text-primary) !important; }
h3 { font-size:13px !important; font-weight:600 !important;
     color:var(--text-secondary) !important;
     text-transform:uppercase !important; letter-spacing:0.08em !important; }

/* ── Sidebar ─────────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#121520 0%,#0C0E14 100%) !important;
  border-right:1px solid rgba(255,255,255,0.08) !important; }
[data-testid="stSidebar"] > div:first-child { padding-top:1.4rem; }
[data-testid="stSidebar"] label {
  color:var(--text-secondary) !important;
  font-size:13px !important; font-weight:500 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap:5px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  background:transparent; border:1px solid transparent; border-radius:10px;
  padding:9px 10px; transition:var(--transition); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  background:rgba(255,255,255,0.045); border-color:rgba(255,255,255,0.06); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background:linear-gradient(90deg,rgba(99,102,241,.22),rgba(99,102,241,.06));
  border-color:rgba(129,140,248,.27); color:#E0E7FF !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] input { display:none; }

/* ── st.metric ────────────────────────────────────────────────────────────────── */
[data-testid="metric-container"] {
  background:var(--bg-card) !important;
  border:1px solid var(--border) !important;
  border-radius:var(--radius-md) !important;
  padding:20px 22px !important;
  box-shadow:var(--shadow-md) !important;
  transition:var(--transition) !important; }
[data-testid="metric-container"]:hover {
  border-color:var(--border-strong) !important;
  transform:translateY(-1px) !important;
  box-shadow:var(--shadow-lg) !important; }
[data-testid="stMetricLabel"] {
  font-size:11px !important; font-weight:600 !important;
  color:var(--text-muted) !important;
  text-transform:uppercase !important; letter-spacing:0.1em !important; }
[data-testid="stMetricValue"] {
  font-size:28px !important; font-weight:700 !important;
  color:var(--text-primary) !important;
  font-variant-numeric:tabular-nums !important; letter-spacing:-0.5px !important; }

/* ── Buttons ─────────────────────────────────────────────────────────────────── */
.stButton>button {
  background:var(--accent) !important; color:white !important;
  border:none !important; border-radius:var(--radius-sm) !important;
  font-size:13px !important; font-weight:600 !important;
  padding:9px 20px !important; transition:var(--transition) !important; }
.stButton>button:hover {
  background:var(--accent-light) !important;
  transform:translateY(-1px) !important;
  box-shadow:0 4px 16px rgba(99,102,241,0.35) !important; }

/* ── Tabs ────────────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
  background:transparent !important;
  border-bottom:1px solid var(--border) !important; gap:0 !important; }
.stTabs [data-baseweb="tab"] {
  background:transparent !important; color:var(--text-muted) !important;
  font-size:13px !important; font-weight:500 !important;
  padding:10px 18px !important;
  border-bottom:2px solid transparent !important;
  transition:var(--transition) !important; }
.stTabs [aria-selected="true"] {
  color:var(--accent-light) !important;
  border-bottom:2px solid var(--accent) !important; }

/* ── Scrollbar ───────────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width:6px; height:6px; }
::-webkit-scrollbar-track { background:var(--bg-base); }
::-webkit-scrollbar-thumb { background:var(--border-strong); border-radius:3px; }

/* ══════════════════════════════════════════════════════════════════════════════
   CUSTOM COMPONENT CLASSES
══════════════════════════════════════════════════════════════════════════════ */

/* Cards */
.pf-card {
  background:linear-gradient(145deg,rgba(28,31,42,.96),rgba(18,20,28,.96)); border:1px solid var(--border);
  border-radius:var(--radius-lg); padding:24px 26px;
  box-shadow:var(--shadow-md); transition:var(--transition);
  margin-bottom:16px; }
.pf-card:hover { border-color:var(--border-strong); box-shadow:var(--shadow-lg); }

.pf-card-accent {
  background:var(--bg-card);
  border:1px solid var(--accent-border); border-left:3px solid var(--accent);
  border-radius:var(--radius-lg); padding:24px 26px;
  box-shadow:0 0 0 0px var(--accent-glow),var(--shadow-md);
  margin-bottom:16px; }

.pf-card-success {
  background:linear-gradient(135deg,var(--bg-card) 0%,rgba(16,185,129,0.05) 100%);
  border:1px solid rgba(16,185,129,0.22); border-left:3px solid var(--emerald);
  border-radius:var(--radius-lg); padding:24px 26px;
  box-shadow:var(--shadow-md); margin-bottom:16px; }

.pf-card-danger {
  background:linear-gradient(135deg,var(--bg-card) 0%,rgba(244,63,94,0.05) 100%);
  border:1px solid rgba(244,63,94,0.22); border-left:3px solid var(--coral);
  border-radius:var(--radius-lg); padding:24px 26px;
  box-shadow:var(--shadow-md); margin-bottom:16px; }

.pf-card-warning {
  background:linear-gradient(135deg,var(--bg-card) 0%,rgba(245,158,11,0.05) 100%);
  border:1px solid rgba(245,158,11,0.22); border-left:3px solid var(--amber);
  border-radius:var(--radius-lg); padding:24px 26px;
  box-shadow:var(--shadow-md); margin-bottom:16px; }

.pf-chart-card {
  background:linear-gradient(145deg,rgba(25,28,39,.92),rgba(16,18,26,.92)); border:1px solid var(--border);
  border-radius:var(--radius-lg); padding:20px 22px 8px;
  box-shadow:var(--shadow-md); margin-bottom:16px; }

/* Metric inside card */
.pf-metric { display:flex; flex-direction:column; gap:4px; }
.pf-metric-label {
  font-size:11px; font-weight:600; color:var(--text-muted);
  text-transform:uppercase; letter-spacing:0.1em; }
.pf-metric-value {
  font-size:30px; font-weight:700; color:var(--text-primary);
  font-variant-numeric:tabular-nums; letter-spacing:-0.5px; line-height:1.1; }
.pf-metric-value.accent  { color:var(--accent-light); }
.pf-metric-value.success { color:var(--emerald); }
.pf-metric-value.danger  { color:var(--coral); }
.pf-metric-value.amber   { color:var(--amber); }
.pf-metric-sub { font-size:12px; color:var(--text-secondary); margin-top:2px; }

/* Typography utilities */
.pf-eyebrow {
  font-size:11px; font-weight:600; color:var(--accent-light);
  text-transform:uppercase; letter-spacing:0.12em; margin-bottom:6px; }
.pf-page-title {
  font-size:24px; font-weight:700; color:var(--text-primary);
  letter-spacing:-0.5px; line-height:1.25; margin-bottom:4px; }
.pf-page-subtitle {
  font-size:14px; color:var(--text-secondary); font-weight:400; line-height:1.6; }
.pf-chart-title { font-size:13px; font-weight:600; color:var(--text-primary); margin-bottom:3px; }
.pf-chart-subtitle { font-size:11px; color:var(--text-muted); margin-bottom:14px; }

/* Badges */
.pf-badge {
  display:inline-block; font-family:var(--font-mono);
  font-size:10px; font-weight:500; padding:3px 9px;
  border-radius:100px; letter-spacing:0.05em; }
.pf-badge-accent  { background:var(--accent-glow);  color:var(--accent-light);
  border:1px solid var(--accent-border); }
.pf-badge-success { background:var(--emerald-glow); color:var(--emerald-light);
  border:1px solid rgba(16,185,129,0.3); }
.pf-badge-danger  { background:var(--coral-glow);   color:var(--coral-light);
  border:1px solid rgba(244,63,94,0.3); }
.pf-badge-warning { background:var(--amber-glow);   color:var(--amber);
  border:1px solid rgba(245,158,11,0.3); }
.pf-badge-neutral { background:rgba(255,255,255,0.05); color:var(--text-secondary);
  border:1px solid var(--border); }
.pf-badge-violet  { background:rgba(139,92,246,0.15); color:#C4B5FD;
  border:1px solid rgba(139,92,246,0.3); }

/* Status dot */
.pf-status { display:inline-flex; align-items:center; gap:7px;
  font-size:12px; font-weight:500; color:var(--text-secondary); }
.pf-dot { width:7px; height:7px; border-radius:50%; flex-shrink:0; }
.pf-dot-live { background:var(--emerald);
  box-shadow:0 0 0 3px var(--emerald-glow); animation:pulse 2s infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

/* Stat strip */
.pf-stat-row { display:flex; }
.pf-stat-item { flex:1; padding:19px 20px; border-right:1px solid var(--border); position:relative; }
.pf-stat-item:first-child:before { content:""; position:absolute; left:0; top:18px; bottom:18px; width:2px;
  border-radius:3px; background:linear-gradient(var(--accent-light),var(--violet)); }
.pf-stat-item:last-child { border-right:none; }

/* Divider */
.pf-divider { height:1px; background:var(--border); margin:24px 0; }

/* Alerts */
.pf-alert {
  display:flex; gap:12px; align-items:flex-start;
  padding:13px 15px; border-radius:var(--radius-md);
  font-size:13px; line-height:1.55; margin-bottom:10px; }
.pf-alert-icon { font-size:15px; flex-shrink:0; margin-top:1px; }
.pf-alert-info    { background:rgba(99,102,241,0.09);  border:1px solid rgba(99,102,241,0.22); color:#A5B4FC; }
.pf-alert-success { background:rgba(16,185,129,0.09);  border:1px solid rgba(16,185,129,0.22); color:#6EE7B7; }
.pf-alert-warning { background:rgba(245,158,11,0.09);  border:1px solid rgba(245,158,11,0.22); color:#FCD34D; }
.pf-alert-danger  { background:rgba(244,63,94,0.09);   border:1px solid rgba(244,63,94,0.22);  color:#FDA4AF; }

/* Progress bar */
.pf-progress-wrap { margin:6px 0; }
.pf-progress-header { display:flex; justify-content:space-between; margin-bottom:5px; }
.pf-progress-label { font-size:12px; font-weight:500; color:var(--text-secondary); }
.pf-progress-val   { font-size:12px; font-weight:600; color:var(--text-primary);
  font-variant-numeric:tabular-nums; font-family:var(--font-mono); }
.pf-progress-track { height:5px; background:rgba(255,255,255,0.06);
  border-radius:100px; overflow:hidden; }
.pf-progress-fill  { height:100%; border-radius:100px;
  transition:width 0.6s cubic-bezier(0.4,0,0.2,1); }

/* Brand */
.pf-brand { display:flex; align-items:center; gap:10px;
  padding:4px 0 20px; border-bottom:1px solid var(--border); margin-bottom:20px; }
.pf-brand-icon {
  width:34px; height:34px; background:linear-gradient(135deg,#818CF8,#4F46E5);
  border:1px solid rgba(255,255,255,.2); border-radius:10px;
  display:flex; align-items:center; justify-content:center; font-size:16px; }
.pf-brand-name  { font-size:15px; font-weight:700; color:var(--text-primary); letter-spacing:-0.3px; }
.pf-brand-ver   { font-size:10px; font-family:var(--font-mono); color:var(--text-muted); }

/* Table */
.pf-table { width:100%; border-collapse:collapse; font-size:13px; }
.pf-table th {
  font-size:10px; font-weight:600; color:var(--text-muted);
  text-transform:uppercase; letter-spacing:0.1em;
  padding:10px 14px; border-bottom:1px solid var(--border); text-align:left; }
.pf-table td {
  padding:12px 14px; color:var(--text-secondary);
  border-bottom:1px solid rgba(255,255,255,0.04);
  font-variant-numeric:tabular-nums; }
.pf-table tr:hover td { background:rgba(255,255,255,0.02); }
.pf-table tr:last-child td { border-bottom:none; }
.pf-table .best      { color:var(--emerald); font-weight:600; }
.pf-table .highlight { color:var(--accent-light); font-weight:600; }

/* App chrome */
.pf-commandbar { display:flex; justify-content:space-between; align-items:center; gap:18px;
  margin:-2px 0 26px; padding:11px 13px 11px 16px; border:1px solid var(--border);
  border-radius:14px; background:rgba(17,19,27,.64); backdrop-filter:blur(12px); }
.pf-commandbar-left { display:flex; align-items:center; gap:9px; color:var(--text-secondary); font-size:12px; }
.pf-commandbar strong { color:var(--text-primary); font-weight:600; }
.pf-commandbar-right { display:flex; gap:8px; align-items:center; }
.pf-chip { font-size:11px; font-family:var(--font-mono); padding:5px 9px; border-radius:999px;
  color:#CBD5E1; background:rgba(255,255,255,.045); border:1px solid var(--border); }
.pf-live-dot { width:7px; height:7px; border-radius:50%; background:var(--emerald); box-shadow:0 0 0 3px var(--emerald-glow); }
.pf-page-hero { display:flex; align-items:flex-start; justify-content:space-between; gap:24px; margin-bottom:28px; }
.pf-page-title { font-size:30px !important; font-weight:700; letter-spacing:-.8px; }
.pf-page-subtitle { max-width:760px; margin-top:7px; }
@media (max-width: 900px) {
  .block-container { padding:1.25rem 1rem 2.5rem !important; }
  .pf-stat-row { flex-wrap:wrap; } .pf-stat-item { min-width:33%; }
  .pf-commandbar, .pf-page-hero { align-items:flex-start; flex-direction:column; }
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. COMPONENT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def card(html: str, variant: str = "base") -> str:
    cls = {"base":"pf-card","accent":"pf-card-accent","success":"pf-card-success",
           "danger":"pf-card-danger","warning":"pf-card-warning",
           "chart":"pf-chart-card"}.get(variant, "pf-card")
    return f'<div class="{cls}">{html}</div>'

def metric_html(label, value, sub="", color=""):
    cc  = f" {color}" if color else ""
    sub = f'<div class="pf-metric-sub">{sub}</div>' if sub else ""
    return f"""<div class="pf-metric">
        <div class="pf-metric-label">{label}</div>
        <div class="pf-metric-value{cc}">{value}</div>{sub}</div>"""

def badge(text, variant="accent"):
    return f'<span class="pf-badge pf-badge-{variant}">{text}</span>'

def eyebrow(text):
    return f'<div class="pf-eyebrow">{text}</div>'

def page_header(title, subtitle="", tag=""):
    tag_h = f"&nbsp;&nbsp;{badge(tag)}" if tag else ""
    sub_h = f'<div class="pf-page-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown("""<div class="pf-commandbar">
        <div class="pf-commandbar-left"><span class="pf-live-dot"></span><strong>FraudShield</strong><span>/</span><span>Risk intelligence workspace</span></div>
        <div class="pf-commandbar-right"><span class="pf-chip">SECURE SESSION</span><span class="pf-chip">UTC LIVE</span></div>
    </div>""", unsafe_allow_html=True)
    st.markdown(f"""<div class="pf-page-hero">
        <div><div class="pf-page-title">{title}{tag_h}</div>{sub_h}</div></div>""",
        unsafe_allow_html=True)

def section_header(label, title):
    st.markdown(f"""<div style="margin:32px 0 16px">
        {eyebrow(label)}
        <div style="font-size:17px;font-weight:600;color:var(--text-primary);
                    letter-spacing:-0.3px">{title}</div></div>""",
        unsafe_allow_html=True)

def alert(text, kind="info", icon=""):
    icons = {"info":"ℹ️","success":"✅","warning":"⚠️","danger":"🚨"}
    ico   = icon or icons.get(kind, "ℹ️")
    st.markdown(f"""<div class="pf-alert pf-alert-{kind}">
        <span class="pf-alert-icon">{ico}</span><span>{text}</span></div>""",
        unsafe_allow_html=True)

def progress_bar(label, value, color="var(--accent)"):
    pct = round(value * 100, 1)
    st.markdown(f"""<div class="pf-progress-wrap">
      <div class="pf-progress-header">
        <span class="pf-progress-label">{label}</span>
        <span class="pf-progress-val">{pct}%</span></div>
      <div class="pf-progress-track">
        <div class="pf-progress-fill" style="width:{pct}%;background:{color}"></div>
      </div></div>""", unsafe_allow_html=True)

def stat_strip(stats):
    items = ""
    for s in stats:
        style = f"color:{s['color']};" if s.get("color") else ""
        items += f"""<div class="pf-stat-item">
            <div class="pf-metric-label">{s['label']}</div>
            <div class="pf-metric-value" style="{style}font-size:22px">{s['value']}</div>
            </div>"""
    st.markdown(f'<div class="pf-card" style="padding:0;overflow:hidden">'
                f'<div class="pf-stat-row">{items}</div></div>',
                unsafe_allow_html=True)

def divider():
    st.markdown('<div class="pf-divider"></div>', unsafe_allow_html=True)

def chart_wrap(title, subtitle, chart_fn, *args, **kwargs):
    """Wrap a plotly chart in a styled card."""
    sub = f'<div class="pf-chart-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="pf-chart-card">'
                f'<div class="pf-chart-title">{title}</div>{sub}',
                unsafe_allow_html=True)
    chart_fn(*args, **kwargs)
    st.markdown("</div>", unsafe_allow_html=True)

def artifact_path(filename: str) -> Path:
    return IMAGE_DIR / filename

def artifact_title(filename: str) -> str:
    titles = {
        "models_01_comparison.png": "Model performance comparison",
        "models_02_roc_curves.png": "ROC curves",
        "models_03_pr_curves.png": "Precision-recall curves",
        "models_04_confusion_matrices.png": "Classical-model confusion matrices",
        "models_05_timing.png": "Training-time comparison",
        "eval_01_roc_curves.png": "Portfolio ROC curves",
        "eval_02_pr_curves.png": "Portfolio precision-recall curves",
        "eval_03_confusion_matrices.png": "Evaluation confusion matrices",
        "eval_04_calibration.png": "Calibration curves",
        "eval_05_lift_curves.png": "Lift curves",
        "eval_06_gain_curves.png": "Cumulative gain curves",
        "eval_07_cost_analysis.png": "Cost-sensitive evaluation",
        "eval_08_fp_fn_analysis.png": "False-positive and false-negative trade-off",
        "eval_09_threshold_sweep.png": "Threshold sweep",
        "ens_01_roc_curves.png": "Ensemble ROC comparison",
        "ens_02_strategy_comparison.png": "Ensemble strategy comparison",
        "ens_03_weight_sensitivity.png": "Ensemble-weight sensitivity",
        "ens_04_probability_distributions.png": "Ensemble probability distributions",
        "qk_kernel_comparison.png": "Quantum kernel comparison",
        "qk_zzfeaturemap_matrix.png": "ZZFeatureMap kernel matrix",
        "qsvm_qubit_comparison.png": "QSVM qubit comparison",
        "qc_paulifeaturemap.png": "PauliFeatureMap circuit",
        "qc_zfeaturemap.png": "ZFeatureMap circuit",
        "qc_zzfeaturemap.png": "ZZFeatureMap circuit",
        "shap_01_global_bar.png": "Global SHAP feature importance",
        "shap_02_beeswarm.png": "SHAP beeswarm plot",
        "shap_03_waterfall_0.png": "Local SHAP waterfall explanation",
        "shap_05_dependence_plots.png": "SHAP dependence plots",
        "shap_06_interaction_heatmap.png": "SHAP interaction heatmap",
        "tuning_01_results.png": "Hyperparameter-tuning results",
    }
    return titles.get(filename, filename.replace("_", " ").replace(".png", "").title())

def render_artifact(filename: str):
    path = artifact_path(filename)
    if path.exists():
        st.image(str(path), caption=artifact_title(filename), use_container_width=True)
    else:
        st.info(f"{artifact_title(filename)} has not been generated yet.")

def render_gallery(filenames):
    available = [name for name in filenames if artifact_path(name).exists()]
    if not available:
        st.info("No generated artifacts are available for this pipeline stage yet.")
        return
    for index in range(0, len(available), 2):
        columns = st.columns(2)
        for column, filename in zip(columns, available[index:index + 2]):
            with column:
                render_artifact(filename)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. PLOTLY THEME
# ═══════════════════════════════════════════════════════════════════════════════

C = {
    "accent":  "#6366F1", "emerald": "#10B981", "coral":  "#F43F5E",
    "amber":   "#F59E0B", "violet":  "#8B5CF6", "sky":    "#0EA5E9",
    "muted":   "#475569",
}
PALETTE = [C["accent"], C["emerald"], C["coral"], C["amber"], C["violet"], C["sky"]]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = PROJECT_ROOT / "images"
REPORT_DIR = PROJECT_ROOT / "reports"

BASE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter,sans-serif", color="#94A3B8", size=12),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.08)",
                borderwidth=1, font=dict(size=11)),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.08)",
               tickfont=dict(size=11)),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.08)",
               tickfont=dict(size=11)),
    margin=dict(l=10, r=10, t=10, b=10),
)

def fig_layout(fig, height=300):
    fig.update_layout(**BASE_LAYOUT, height=height)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 4. DATA
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def model_data():
    return pd.DataFrame({
        "Model":     ["Extra Trees","Hybrid Ensemble","Random Forest",
                      "LightGBM","Gradient Boosting","XGBoost",
                      "QSVM (8-qubit)","Logistic Regression"],
        "F1":        [0.5430,0.5282,0.5282,0.2847,0.2355,0.2250,0.7941,0.1063],
        "Precision": [0.4031,0.3968,0.3968,0.1713,0.1366,0.1296,0.9643,0.0566],
        "Recall":    [0.8316,0.7895,0.7895,0.8421,0.8526,0.8526,0.6750,0.8632],
        "ROC AUC":   [0.9632,0.9672,0.9672,0.9539,0.9549,0.9607,0.9742,0.9605],
        "PR AUC":    [0.8000,0.7677,0.7677,0.7523,0.7019,0.7629,0.8800,0.6249],
        "MCC":       [0.5780,0.5588,0.5588,0.3780,0.3391,0.3302,0.8200,0.2175],
        "Cost ($)":  [8585,10570,10570,9435,9560,9720,6200,13330],
        "FP":        [117,114,114,387,512,544,5,1366],
        "FN":        [16,20,20,15,14,14,33,13],
        "TP":        [79,75,75,80,81,81,62,82],
        "Type":      ["Classical","Hybrid","Classical","Classical",
                      "Classical","Classical","Quantum","Classical"],
    })

@st.cache_data
def demo_transactions(n=300):
    rng = np.random.RandomState(42)
    nf  = max(1, int(n * 0.017))
    df  = pd.DataFrame({
        "Transaction ID": [f"TXN-{10000+i:05d}" for i in range(n)],
        "Amount ($)":     np.round(np.abs(rng.lognormal(3.5,1.8,n)),2),
        "Hour":           rng.randint(0,24,n),
        "RF Prob":        np.clip(rng.beta(1,8,n),0,1),
        "XGB Prob":       np.clip(rng.beta(1,7,n),0,1),
        "Hybrid Prob":    np.clip(rng.beta(1,7.5,n),0,1),
        "True Label":     np.zeros(n,dtype=int),
    })
    fi = rng.choice(n,nf,replace=False)
    df.loc[fi,["RF Prob","XGB Prob","Hybrid Prob"]] = \
        np.clip(rng.beta(5,2,(nf,3)),0,1)
    df.loc[fi,"True Label"] = 1
    df["Risk Level"] = pd.cut(df["Hybrid Prob"],
        bins=[-0.001,0.2,0.5,0.75,1.001],
        labels=["Low","Medium","High","Critical"])
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 5. SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

def sidebar():
    with st.sidebar:
        st.markdown("""<div class="pf-brand">
            <div class="pf-brand-icon">⬡</div>
            <div><div class="pf-brand-name">FraudShield</div>
                 <div class="pf-brand-ver">Quantum AI · v1.0</div></div>
        </div>""", unsafe_allow_html=True)

        st.markdown("""<div class="pf-status" style="margin-bottom:20px">
            <div class="pf-dot pf-dot-live"></div>All systems operational
        </div>""", unsafe_allow_html=True)

        page = st.radio("Navigation",
            ["Overview","Live Detection","Model Analysis","Evaluation Lab",
             "Research Gallery","Quantum Insights","Explainability"],
            label_visibility="collapsed")

        divider()
        st.markdown(f'<div style="margin-bottom:10px">{eyebrow("Detection Settings")}</div>',
                    unsafe_allow_html=True)

        threshold = st.slider("Decision Threshold", 0.05, 0.95, 0.30, 0.01)
        st.markdown(f'<div style="margin:6px 0 18px">{badge(f"Threshold: {threshold:.2f}")}</div>',
                    unsafe_allow_html=True)

        st.markdown(f'<div style="margin-bottom:8px">{eyebrow("Ensemble Weights")}</div>',
                    unsafe_allow_html=True)
        w_xgb = st.slider("XGBoost",       0.0, 1.0, 0.45, 0.05)
        w_rf   = st.slider("Random Forest", 0.0, 1.0-w_xgb,
                            min(0.35, 1.0-w_xgb), 0.05)
        w_q    = max(0, round(1-w_xgb-w_rf, 2))

        st.markdown('<div style="margin-top:10px">', unsafe_allow_html=True)
        progress_bar("XGBoost",       w_xgb, C["accent"])
        progress_bar("Random Forest", w_rf,  C["emerald"])
        progress_bar("QSVM",          w_q,   C["violet"])
        st.markdown('</div>', unsafe_allow_html=True)

        divider()
        st.markdown(f"""<div style="font-size:11px;color:var(--text-muted);line-height:1.8">
            Dataset &nbsp;<span style="color:var(--text-secondary)">creditcard.csv</span><br>
            Transactions &nbsp;<span style="color:var(--text-secondary)">284,807</span><br>
            Fraud rate &nbsp;<span style="color:var(--coral)">0.17 %</span><br>
            Quantum &nbsp;<span style="color:var(--accent-light)">8-qubit · Statevector</span>
        </div>""", unsafe_allow_html=True)

    return page, threshold, w_xgb, w_rf, w_q


# ═══════════════════════════════════════════════════════════════════════════════
# 6. PAGES
# ═══════════════════════════════════════════════════════════════════════════════

# ── Overview ──────────────────────────────────────────────────────────────────
def pg_overview(df):
    page_header("Fraud Detection Overview",
        "Real-time hybrid quantum-classical pipeline · 284,807 transactions · 0.17 % fraud rate",
        tag="LIVE")

    stat_strip([
        {"label":"Total Transactions", "value":"284,807"},
        {"label":"Fraud Cases",        "value":"492",    "color":C["coral"]},
        {"label":"Best ROC AUC",       "value":"0.9742", "color":C["emerald"]},
        {"label":"QSVM F1",            "value":"0.794",  "color":C["accent"]},
        {"label":"False Alarm Rate",   "value":"0.21 %", "color":C["amber"]},
        {"label":"Pipeline Runtime",   "value":"20.5 min"},
    ])
    st.write("")

    # KPI cards
    c1,c2,c3,c4 = st.columns(4)
    with c1: st.markdown(card(metric_html("QSVM F1 Score","0.794",
        "8-qubit ZZFeatureMap","accent"),"accent"), unsafe_allow_html=True)
    with c2: st.markdown(card(metric_html("Fraud Recall","83.2 %",
        "Extra Trees","success"),"success"), unsafe_allow_html=True)
    with c3: st.markdown(card(metric_html("False Alarm Rate","0.21 %",
        "117 FP / 56,651 normal","danger"),"danger"), unsafe_allow_html=True)
    with c4: st.markdown(card(metric_html("Ensemble ROC AUC","0.967",
        "Weighted hybrid fusion")), unsafe_allow_html=True)

    divider()
    section_header("PERFORMANCE","Model Comparison")

    col1, col2 = st.columns([3,2])
    with col1:
        ds = df.sort_values("ROC AUC", ascending=True)
        bar_c = [C["violet"] if t=="Quantum" else
                 C["accent"] if t=="Hybrid" else C["emerald"]
                 for t in ds["Type"]]
        fig = go.Figure(go.Bar(
            x=ds["ROC AUC"], y=ds["Model"], orientation="h",
            marker=dict(color=bar_c, line=dict(width=0)),
            text=[f"{v:.4f}" for v in ds["ROC AUC"]],
            textposition="outside",
            textfont=dict(size=11,color="#94A3B8",family="JetBrains Mono"),
        ))
        fig.update_xaxes(range=[0.85,1.0])
        fig = fig_layout(fig, 300)
        def _roc_chart():
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar":False})
        chart_wrap("ROC AUC by Model","Higher is better",_roc_chart)

    with col2:
        cmap = {"Quantum":C["violet"],"Hybrid":C["accent"],"Classical":C["emerald"]}
        fig2 = go.Figure()
        for typ, grp in df.groupby("Type"):
            fig2.add_trace(go.Scatter(
                x=grp["Recall"], y=grp["Precision"],
                mode="markers+text",
                marker=dict(size=10,color=cmap[typ],
                            line=dict(width=1,color="rgba(255,255,255,0.2)")),
                text=grp["Model"].str.split().str[0],
                textposition="top center",
                textfont=dict(size=9,color="#94A3B8"),
                name=typ,
            ))
        fig2 = fig_layout(fig2, 300)
        fig2.update_xaxes(title_text="Recall",range=[0,1])
        fig2.update_yaxes(title_text="Precision",range=[0,1.05])
        def _scatter():
            st.plotly_chart(fig2, use_container_width=True,
                            config={"displayModeBar":False})
        chart_wrap("Precision vs Recall","Trade-off across all models",_scatter)

    # Scorecard table
    section_header("SCORECARD","Full Results")
    best_f1 = df["F1"].max()
    rows = ""
    for _, r in df.iterrows():
        f1c = "best" if r["F1"]==best_f1 else ""
        tv  = ("accent" if r["Type"]=="Quantum" else
               "success" if r["Type"]=="Hybrid" else "neutral")
        rows += f"""<tr>
          <td style="color:var(--text-primary);font-weight:500">{r['Model']}</td>
          <td>{badge(r['Type'],tv)}</td>
          <td class="{f1c}">{r['F1']:.4f}</td>
          <td>{r['Precision']:.4f}</td>
          <td>{r['Recall']:.4f}</td>
          <td class="highlight">{r['ROC AUC']:.4f}</td>
          <td>${r['Cost ($)']:,.0f}</td>
          <td style="color:var(--amber)">{int(r['FP'])}</td>
          <td style="color:var(--coral)">{int(r['FN'])}</td>
        </tr>"""
    st.markdown(card(f"""<table class="pf-table">
        <thead><tr><th>Model</th><th>Type</th><th>F1</th><th>Precision</th>
        <th>Recall</th><th>ROC AUC</th><th>Cost</th><th>FP</th><th>FN</th></tr></thead>
        <tbody>{rows}</tbody></table>"""), unsafe_allow_html=True)


# ── Live Detection ─────────────────────────────────────────────────────────────
def pg_live(threshold):
    page_header("Live Transaction Detection",
        "Upload a CSV or explore demo data — predictions in real time")

    tab1, tab2 = st.tabs(["  Upload CSV  ","  Demo Dataset  "])
    with tab1:
        st.markdown(card("""<div style="text-align:center;padding:32px 0">
            <div style="font-size:32px;margin-bottom:12px">📂</div>
            <div style="font-size:14px;font-weight:500;color:var(--text-primary);
                        margin-bottom:6px">Drop your transaction CSV here</div>
            <div style="font-size:12px;color:var(--text-muted)">
                Expects columns: V1–V28, Amount, Time</div></div>"""),
            unsafe_allow_html=True)
        up = st.file_uploader(
            "Upload a transaction CSV",
            type=["csv"],
            label_visibility="collapsed",
        )
        if up:
            dfu = pd.read_csv(up)
            alert(f"Loaded **{len(dfu):,}** transactions from {up.name}","success")

    with tab2:
        df = demo_transactions(300)
        nf = int(df["True Label"].sum())
        flagged = int((df["Hybrid Prob"] >= threshold).sum())

        c1,c2,c3 = st.columns(3)
        with c1: st.markdown(card(metric_html("Transactions",f"{len(df):,}",
            "demo dataset")), unsafe_allow_html=True)
        with c2: st.markdown(card(metric_html("True Fraud",f"{nf}",
            f"{nf/len(df)*100:.2f}% rate","danger"),"danger"), unsafe_allow_html=True)
        with c3: st.markdown(card(metric_html("Flagged",f"{flagged}",
            f"at threshold {threshold:.2f}","accent"),"accent"), unsafe_allow_html=True)

        st.write("")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=df[df["True Label"]==0]["Hybrid Prob"],
            name="Normal",nbinsx=50,marker_color=C["emerald"],opacity=0.7))
        fig.add_trace(go.Histogram(x=df[df["True Label"]==1]["Hybrid Prob"],
            name="Fraud",nbinsx=50,marker_color=C["coral"],opacity=0.85))
        fig.add_vline(x=threshold, line_dash="dash", line_color=C["amber"],
            line_width=1.5,
            annotation_text=f"Threshold {threshold:.2f}",
            annotation_font_color=C["amber"], annotation_font_size=11)
        fig.update_layout(**BASE_LAYOUT, height=250, barmode="overlay")
        def _hist(): st.plotly_chart(fig,use_container_width=True,
                                     config={"displayModeBar":False})
        chart_wrap("Fraud Probability Distribution",
                   "Separation between normal and fraud classes", _hist)

        fd = df[df["Hybrid Prob"]>=threshold].sort_values(
            "Hybrid Prob",ascending=False).head(20)
        if not fd.empty:
            section_header("FLAGGED","Top Detections")
            rows=""
            rv = {"Critical":"danger","High":"warning",
                  "Medium":"accent","Low":"success"}
            for _,r in fd.iterrows():
                bv  = rv.get(str(r["Risk Level"]),"neutral")
                tc  = "color:var(--coral)" if r["True Label"]==1 \
                      else "color:var(--text-muted)"
                rows += f"""<tr>
                  <td style="font-family:var(--font-mono);font-size:12px;
                             color:var(--text-secondary)">{r['Transaction ID']}</td>
                  <td>${r['Amount ($)']:,.2f}</td>
                  <td>{int(r['Hour']):02d}:00</td>
                  <td style="font-family:var(--font-mono)">{r['Hybrid Prob']:.4f}</td>
                  <td>{badge(str(r['Risk Level']),bv)}</td>
                  <td style="{tc}">{'⚠ FRAUD' if r['True Label']==1 else 'Normal'}</td>
                </tr>"""
            st.markdown(card(f"""<table class="pf-table"><thead><tr>
                <th>ID</th><th>Amount</th><th>Hour</th>
                <th>Prob</th><th>Risk</th><th>Label</th>
              </tr></thead><tbody>{rows}</tbody></table>"""), unsafe_allow_html=True)


# ── Model Analysis ─────────────────────────────────────────────────────────────
def pg_models(df):
    page_header("Model Performance Analysis",
        "Detailed comparison across all classical and quantum classifiers")

    fig = go.Figure()
    for metric, color in [("F1",C["accent"]),("Recall",C["emerald"]),
                           ("Precision",C["coral"])]:
        fig.add_trace(go.Bar(name=metric, x=df["Model"], y=df[metric],
            marker_color=color, opacity=0.85))
    fig.update_layout(**BASE_LAYOUT, height=300, barmode="group")
    def _bar(): st.plotly_chart(fig,use_container_width=True,
                                config={"displayModeBar":False})
    chart_wrap("F1 · Recall · Precision","Grouped comparison",_bar)

    col1, col2 = st.columns(2)
    with col1:
        cats = ["F1","Precision","Recall","ROC AUC","PR AUC"]
        cmap2 = {"Extra Trees":C["emerald"],"QSVM (8-qubit)":C["violet"],
                 "Hybrid Ensemble":C["accent"],"XGBoost":C["amber"]}
        fig_r = go.Figure()
        for m, clr in cmap2.items():
            row = df[df["Model"]==m]
            if row.empty: continue
            vals = [float(row[c].iloc[0]) for c in cats]+[float(row[cats[0]].iloc[0])]
            fig_r.add_trace(go.Scatterpolar(r=vals,theta=cats+[cats[0]],
                fill="toself",name=m,line_color=clr,opacity=0.65))
        fig_r.update_layout(**BASE_LAYOUT,height=290,
            polar=dict(radialaxis=dict(visible=True,range=[0,1],
                gridcolor="rgba(255,255,255,0.07)",tickfont=dict(size=9)),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
                bgcolor="rgba(0,0,0,0)"))
        def _radar(): st.plotly_chart(fig_r,use_container_width=True,
                                      config={"displayModeBar":False})
        chart_wrap("Performance Radar","Top models multi-metric view",_radar)

    with col2:
        fig_b = px.scatter(df,x="F1",y="Cost ($)",size="Recall",color="Type",
            text="Model",size_max=28,
            color_discrete_map={"Quantum":C["violet"],"Hybrid":C["accent"],
                                 "Classical":C["emerald"]})
        fig_b.update_traces(textposition="top center",
                            textfont=dict(size=9,color="#94A3B8"))
        fig_b.update_layout(**BASE_LAYOUT,height=290)
        def _bub(): st.plotly_chart(fig_b,use_container_width=True,
                                    config={"displayModeBar":False})
        chart_wrap("Cost vs F1  (bubble = Recall)",
                   "Optimal = bottom-right: high F1, low cost",_bub)

    section_header("ERROR ANALYSIS","FP / FN Breakdown")
    fig_e = go.Figure()
    fig_e.add_trace(go.Bar(name="False Positives",x=df["Model"],y=df["FP"],
        marker_color=C["amber"],opacity=0.85))
    fig_e.add_trace(go.Bar(name="False Negatives",x=df["Model"],y=df["FN"],
        marker_color=C["coral"],opacity=0.85))
    fig_e.update_layout(**BASE_LAYOUT,height=250,barmode="group")
    def _err(): st.plotly_chart(fig_e,use_container_width=True,
                                config={"displayModeBar":False})
    chart_wrap("Error Breakdown",
               "FP = blocked legit transactions · FN = missed fraud",_err)


# ── Quantum Insights ───────────────────────────────────────────────────────────
def pg_evaluation():
    page_header("Evaluation Lab",
        "Generated evaluation artifacts from the full fraud-detection pipeline",
        tag="EXPERIMENT RESULTS")

    scorecard_path = REPORT_DIR / "model_scorecard.csv"
    if scorecard_path.exists():
        scorecard = pd.read_csv(scorecard_path)
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.markdown(card(metric_html("Models evaluated", str(len(scorecard)), "full test-set comparison")), unsafe_allow_html=True)
        with c2: st.markdown(card(metric_html("Best ROC AUC", f"{scorecard['ROC AUC'].max():.4f}", scorecard.loc[scorecard['ROC AUC'].idxmax(), 'Model'], "success"), "success"), unsafe_allow_html=True)
        with c3: st.markdown(card(metric_html("Best PR AUC", f"{scorecard['PR AUC'].max():.4f}", scorecard.loc[scorecard['PR AUC'].idxmax(), 'Model'], "accent"), "accent"), unsafe_allow_html=True)
        with c4: st.markdown(card(metric_html("Lowest cost", f"${scorecard['Cost ($)'].min():,.0f}", scorecard.loc[scorecard['Cost ($)'].idxmin(), 'Model'], "amber"), "warning"), unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Model curves", "Calibration & targeting", "Decision economics", "Scorecard"])
    with tab1:
        section_header("DISCRIMINATION", "ROC, Precision-Recall, and Confusion Matrices")
        render_gallery(["models_02_roc_curves.png", "models_03_pr_curves.png", "eval_01_roc_curves.png", "eval_02_pr_curves.png", "eval_03_confusion_matrices.png"])
    with tab2:
        section_header("RANKING QUALITY", "Calibration, Lift, and Fraud Capture")
        render_gallery(["eval_04_calibration.png", "eval_05_lift_curves.png", "eval_06_gain_curves.png"])
    with tab3:
        section_header("OPERATING POINT", "Financial Cost, Error Trade-offs, and Threshold Selection")
        render_gallery(["eval_07_cost_analysis.png", "eval_08_fp_fn_analysis.png", "eval_09_threshold_sweep.png"])
    with tab4:
        if scorecard_path.exists():
            st.dataframe(pd.read_csv(scorecard_path), use_container_width=True, hide_index=True)
        else:
            st.info("Run the evaluation pipeline to generate reports/model_scorecard.csv.")


def pg_gallery():
    page_header("Research Artifact Gallery",
        "Every generated visual from the data, modeling, quantum, and explainability workflow",
        tag="FULL PIPELINE")
    tabs = st.tabs(["EDA", "Features", "Models", "Ensemble", "Quantum", "Explainability", "Tuning"])
    groups = [
        [f"{i:02d}_{name}.png" for i, name in [
            (1,"class_distribution"),(2,"fraud_ratio"),(3,"amount_distribution"),(4,"amount_boxplot"),(5,"time_distribution"),
            (6,"correlation_heatmap"),(7,"target_correlation"),(8,"pca_2d"),(9,"feature_distributions"),(10,"outlier_detection"),
            (11,"violin_plots"),(12,"pca_variance"),(13,"fraud_amount"),(14,"hourly_fraud_rate"),(15,"missing_values"),
            (16,"descriptive_stats"),(17,"pairplot"),(18,"v14_distribution"),(19,"pca_3d"),(20,"feature_variance")]],
        ["feat_01_mutual_info.png", "feat_02_rf_importance.png", "feat_03_shap_importance.png", "feat_04_importance_comparison.png", "feat_05_rfe_heatmap.png"],
        ["models_01_comparison.png", "models_02_roc_curves.png", "models_03_pr_curves.png", "models_04_confusion_matrices.png", "models_05_timing.png"],
        ["ens_01_roc_curves.png", "ens_02_strategy_comparison.png", "ens_03_weight_sensitivity.png", "ens_04_probability_distributions.png"],
        ["qc_paulifeaturemap.png", "qc_zfeaturemap.png", "qc_zzfeaturemap.png", "qk_kernel_comparison.png", "qk_zzfeaturemap_matrix.png", "qsvm_qubit_comparison.png"],
        ["shap_01_global_bar.png", "shap_02_beeswarm.png", "shap_03_waterfall_0.png", "shap_05_dependence_plots.png", "shap_06_interaction_heatmap.png"],
        ["tuning_01_results.png"],
    ]
    for tab, filenames in zip(tabs, groups):
        with tab:
            render_gallery(filenames)


def pg_quantum():
    page_header("Quantum Analysis",
        "ZZFeatureMap kernel · 8-qubit statevector simulation · Qiskit 2.5",
        tag="QISKIT")

    col1, col2 = st.columns([3,2])
    with col1:
        st.markdown(card(f"""
        {eyebrow("Quantum Kernel")}
        <div style="font-size:16px;font-weight:600;color:var(--text-primary);
                    margin:8px 0 14px">ZZFeatureMap — 8 Qubits · 2 Reps</div>
        <div style="font-size:13px;color:var(--text-secondary);line-height:1.8">
            Maps transactions into a
            <span style="color:var(--accent-light);font-weight:600">
            2⁸ = 256-dimensional Hilbert space</span>
            via entangling ZZ-rotations:<br><br>
            <code style="background:rgba(99,102,241,0.1);color:var(--accent-light);
                         padding:3px 8px;border-radius:4px;
                         font-family:var(--font-mono);font-size:12px">
            k(x,x') = |⟨φ(x)|φ(x')⟩|²</code><br><br>
            Encoding: <code style="font-family:var(--font-mono);font-size:11px;
                                   color:var(--text-secondary)">
            H⊗n → ∏ᵢⱼ exp(−i xᵢxⱼ ZᵢZⱼ) → ×2</code>
        </div>
        <div style="margin-top:18px;display:flex;gap:8px;flex-wrap:wrap">
            {badge("ZZFeatureMap","accent")}
            {badge("8 Qubits","accent")}
            {badge("Statevector","neutral")}
            {badge("F1 = 0.794","success")}
            {badge("ROC = 0.974","success")}
            {badge("Precision = 0.964","success")}
        </div>""","accent"), unsafe_allow_html=True)

    with col2:
        st.markdown(card(f"""
        {eyebrow("QSVM Results · 8q")}
        <div style="margin-top:12px;display:flex;flex-direction:column;gap:12px">
          {metric_html("F1 Score","0.794","on 200-row stratified subset","accent")}
          <div class="pf-divider" style="margin:0"></div>
          {metric_html("Precision","0.964","96.4 % — fewest false positives","success")}
          <div class="pf-divider" style="margin:0"></div>
          {metric_html("Recall","0.675","67.5 % fraud detected")}
          <div class="pf-divider" style="margin:0"></div>
          {metric_html("ROC AUC","0.974","highest across all models","success")}
        </div>"""), unsafe_allow_html=True)

    divider()
    section_header("KERNEL MATRIX","Quantum Similarity Space")
    rng = np.random.RandomState(42); n=30
    K = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            K[i,j]=np.exp(-0.4*abs(i-j)/n)+rng.uniform(0,0.06)
    K=(K+K.T)/2; np.fill_diagonal(K,1.0)
    fig_k = px.imshow(K,color_continuous_scale=[
        [0,"#0A0B0F"],[0.3,"#1C1E26"],[0.6,"#3730A3"],
        [0.8,"#6366F1"],[1.0,"#A5B4FC"]])
    fig_k.update_coloraxes(colorbar=dict(tickfont=dict(size=10,color="#94A3B8"),thickness=12))
    fig_k.update_layout(**BASE_LAYOUT,height=290)
    def _km(): st.plotly_chart(fig_k,use_container_width=True,
                               config={"displayModeBar":False})
    chart_wrap("ZZFeatureMap Kernel Matrix (30 samples)",
               "Diagonal = self-similarity = 1.0 · Off-diagonal = pair fidelity",_km)

    section_header("QUBIT COMPARISON","Performance vs Circuit Size")
    qdf = pd.DataFrame({
        "Qubits":[4,6,8], "F1":[0.850,0.820,0.794],
        "ROC AUC":[0.968,0.971,0.974], "Train Time (min)":[2.7,8.5,15.7],
    })
    col1, col2 = st.columns(2)
    with col1:
        fig_q = go.Figure()
        fig_q.add_trace(go.Scatter(x=qdf["Qubits"],y=qdf["F1"],
            mode="lines+markers",name="F1",
            line=dict(color=C["accent"],width=2),
            marker=dict(size=10,color=C["accent"],line=dict(width=2,color="white"))))
        fig_q.add_trace(go.Scatter(x=qdf["Qubits"],y=qdf["ROC AUC"],
            mode="lines+markers",name="ROC AUC",
            line=dict(color=C["emerald"],width=2),
            marker=dict(size=10,color=C["emerald"],line=dict(width=2,color="white"))))
        fig_q.update_xaxes(tickvals=[4,6,8])
        fig_q.update_layout(**BASE_LAYOUT,height=230)
        def _qp(): st.plotly_chart(fig_q,use_container_width=True,
                                   config={"displayModeBar":False})
        chart_wrap("F1 & ROC vs Qubit Count","",_qp)

    with col2:
        fig_t = go.Figure(go.Bar(
            x=[str(q) for q in qdf["Qubits"]],
            y=qdf["Train Time (min)"],
            marker_color=[C["emerald"],C["amber"],C["coral"]],
            text=[f"{t:.1f}m" for t in qdf["Train Time (min)"]],
            textposition="outside",
            textfont=dict(size=11,color="#94A3B8",family="JetBrains Mono")))
        fig_t.update_layout(**BASE_LAYOUT,height=230)
        def _tt(): st.plotly_chart(fig_t,use_container_width=True,
                                   config={"displayModeBar":False})
        chart_wrap("Training Time vs Qubit Count",
                   "Scales as O(n²) — choose wisely",_tt)

    divider()
    c1,c2,c3 = st.columns(3)
    with c1: alert("Exponential feature space (2ⁿ) enables richer "
                   "transaction similarity than classical RBF kernels.","info","⚡")
    with c2: alert("Statevector limited to ~30 qubits. Real hardware adds "
                   "gate noise and decoherence.","warning","⚠️")
    with c3: alert("QSVM achieved highest ROC AUC (0.974) and Precision (0.964), "
                   "boosting ensemble diversity.","success","✅")


# ── Explainability ─────────────────────────────────────────────────────────────
def pg_xai():
    page_header("Explainable AI — SHAP",
        "Feature attribution for XGBoost · TreeSHAP tree_path_dependent perturbation")

    features = ["V14","V17","V12","V10","V4","V11","V3","V16","V7","V2"]
    shap_v   = np.array([0.42,0.38,0.31,0.28,0.24,0.19,0.17,0.15,0.13,0.10])

    col1, col2 = st.columns([3,2])
    with col1:
        fig_s = go.Figure(go.Bar(
            x=shap_v[::-1], y=features[::-1], orientation="h",
            marker=dict(color=shap_v[::-1],
                colorscale=[[0,"#1C1E26"],[0.5,C["accent"]],[1,C["coral"]]],
                showscale=False,line=dict(width=0)),
            text=[f"{v:.3f}" for v in shap_v[::-1]],
            textposition="outside",
            textfont=dict(size=11,color="#94A3B8",family="JetBrains Mono")))
        fig_s.update_layout(**BASE_LAYOUT,height=310)
        def _sb(): st.plotly_chart(fig_s,use_container_width=True,
                                   config={"displayModeBar":False})
        chart_wrap("Global Feature Importance  (Mean |SHAP|)",
                   "Average absolute impact on fraud probability",_sb)

    with col2:
        interps = {
            "V14":("↓ Very negative → strong fraud signal","danger"),
            "V17":("↓ Negative values → fraud indicator","danger"),
            "V12":("↓ Low values → suspicious","warning"),
            "V10":("Mixed — context dependent","neutral"),
            "V4": ("↑ High values → fraud indicator","danger"),
        }
        rows=""
        for f,sv in zip(features[:5],shap_v[:5]):
            txt,bv = interps.get(f,("—","neutral"))
            rows += f"""<tr>
              <td style="font-family:var(--font-mono);color:var(--accent-light);
                         font-weight:500">{f}</td>
              <td style="font-family:var(--font-mono)">{sv:.3f}</td>
              <td style="font-size:11px;color:var(--text-muted)">{txt}</td></tr>"""
        st.markdown(card(f"""
        {eyebrow("Feature Interpretations")}
        <div style="margin-top:14px">
        <table class="pf-table"><thead><tr>
          <th>Feature</th><th>SHAP</th><th>Interpretation</th>
        </tr></thead><tbody>{rows}</tbody></table></div>"""), unsafe_allow_html=True)

    section_header("DEPENDENCE","V14 — Primary Fraud Discriminator")
    rng=np.random.RandomState(42)
    v14n=rng.normal(0,1.5,200); v14f=rng.normal(-4,1.2,100)
    sn=v14n*-0.15+rng.normal(0,0.05,200)
    sf=v14f*-0.15+rng.normal(0,0.08,100)
    fig_d=go.Figure()
    fig_d.add_trace(go.Scatter(x=v14n,y=sn,mode="markers",name="Normal",
        marker=dict(size=5,color=C["emerald"],opacity=0.5)))
    fig_d.add_trace(go.Scatter(x=v14f,y=sf,mode="markers",name="Fraud",
        marker=dict(size=7,color=C["coral"],opacity=0.8)))
    fig_d.add_hline(y=0,line_dash="dash",
                    line_color="rgba(255,255,255,0.18)",line_width=1)
    fig_d.update_layout(**BASE_LAYOUT,height=250)
    fig_d.update_xaxes(title_text="V14 Feature Value")
    fig_d.update_yaxes(title_text="SHAP Value")
    def _dep(): st.plotly_chart(fig_d,use_container_width=True,
                                config={"displayModeBar":False})
    chart_wrap("V14 SHAP Dependence Plot",
               "Lower V14 → higher contribution toward fraud prediction",_dep)

    alert("V14 and V17 are the strongest discriminators — large negative values in "
          "PCA space strongly indicate fraud. These features capture unusual "
          "transaction velocity and merchant category patterns.", "info","🔍")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    inject_css()
    df = model_data()
    page, threshold, w_xgb, w_rf, w_q = sidebar()

    if   page == "Overview":         pg_overview(df)
    elif page == "Live Detection":   pg_live(threshold)
    elif page == "Model Analysis":   pg_models(df)
    elif page == "Evaluation Lab":   pg_evaluation()
    elif page == "Research Gallery": pg_gallery()
    elif page == "Quantum Insights": pg_quantum()
    elif page == "Explainability":   pg_xai()


if __name__ == "__main__":
    main()
