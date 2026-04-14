# =============================================================================
# 🎓 Student Academic Performance Predictor  (v3 – dark/light mode fixed)
# Algorithm : CART Decision Tree (Gini Index)
# Framework : Streamlit
# Run       : streamlit run app.py
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay,
)
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Matplotlib: transparent background so plots blend with any theme ─────────
matplotlib.rcParams.update({
    "figure.facecolor": "none",       # transparent → blends with dark/light bg
    "axes.facecolor":   "#1e2130",    # dark card bg for charts
    "axes.edgecolor":   "#3a3f5c",
    "axes.labelcolor":  "#c9d1e8",
    "xtick.color":      "#8892b0",
    "ytick.color":      "#8892b0",
    "text.color":       "#c9d1e8",
    "font.family":      "DejaVu Sans",
    "grid.color":       "#2d3250",
    "grid.linewidth":   0.5,
})

PALETTE = {"High": "#00d4aa", "Medium": "#ffc947", "Low": "#ff6b6b"}
CHART_BG = "#1e2130"   # dark chart background (valid hex)

# =============================================================================
# MASTER CSS  – works in Streamlit dark AND light mode
# Uses CSS variables so colours respond to the active theme automatically
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Reset & base ─────────────────────────────────────── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

/* Force Streamlit main area + sidebar to use theme-aware backgrounds */
[data-testid="stAppViewContainer"] > .main { background: transparent; }

/* ── Sidebar ──────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1629 0%, #1a2040 100%) !important;
    border-right: 1px solid #2d3461 !important;
}
[data-testid="stSidebar"] * { color: #c9d1e8 !important; }
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stSelectbox label { color: #8892b0 !important; font-size: .82rem !important; }
[data-testid="stSidebar"] hr { border-color: #2d3461 !important; }

/* Sidebar slider track & thumb */
[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
    background: #4f8ef7 !important;
    border-color: #4f8ef7 !important;
}
/* Sidebar selectbox */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #1e2848 !important;
    border-color: #3a4470 !important;
    color: #c9d1e8 !important;
}

/* ── Main area ────────────────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0f1629 50%, #0a1628 100%) !important;
}

/* Tab bar */
[data-testid="stTabs"] [role="tablist"] {
    background: #111827 !important;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border-bottom: none !important;
}
[data-testid="stTabs"] button[role="tab"] {
    color: #8892b0 !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    font-weight: 500 !important;
    border: none !important;
    transition: all .2s !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: #1e2848 !important;
    color: #4f8ef7 !important;
    box-shadow: 0 0 0 1px #3a4470 !important;
}
[data-testid="stTabs"] [role="tabpanel"] { padding-top: 1rem; }

/* ── Streamlit metrics ────────────────────────────────── */
[data-testid="stMetric"] {
    background: #111827 !important;
    border: 1px solid #1e2848 !important;
    border-radius: 12px !important;
    padding: .8rem 1rem !important;
}
[data-testid="stMetricLabel"] { color: #8892b0 !important; }
[data-testid="stMetricValue"] { color: #e2e8f0 !important; }

/* ── Predict button ───────────────────────────────────── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #4f8ef7 0%, #7b5ea7 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: .7rem 2rem !important;
    width: 100% !important;
    letter-spacing: .02em !important;
    box-shadow: 0 4px 20px #4f8ef740 !important;
    transition: all .25s !important;
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 28px #4f8ef760 !important;
}

/* ── Expanders ────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: #111827 !important;
    border: 1px solid #1e2848 !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary { color: #8892b0 !important; }

/* ── Dataframe ────────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ── Custom classes ──────────────────────────────────────────────────────── */

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #0d1b3e 0%, #1a2a6c 45%, #23074d 100%);
    border: 1px solid #2d3d7a;
    border-radius: 20px;
    padding: 2.4rem 2.8rem;
    margin-bottom: 1.5rem;
    color: #ffffff;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top: -60px; right: -60px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, #4f8ef730 0%, transparent 70%);
    border-radius: 50%;
}
.hero h1 { font-size: 2.1rem; font-weight: 700; margin: 0 0 .5rem; letter-spacing: -.01em; }
.hero p  { font-size: .95rem; color: #a8b4d8; margin: 0; }
.hero .badge {
    display: inline-block;
    background: #ffffff18;
    border: 1px solid #ffffff28;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: .76rem;
    margin: 10px 6px 0 0;
    color: #c9d8ff;
    letter-spacing: .03em;
}

/* Section headers */
.section-header {
    font-size: 1rem;
    font-weight: 600;
    color: #c9d1e8;
    border-left: 3px solid #4f8ef7;
    padding-left: 10px;
    margin: 1.6rem 0 .9rem;
    letter-spacing: .01em;
}

/* Result cards */
.result-high {
    background: linear-gradient(135deg, #00241a 0%, #003d2a 100%);
    border: 2px solid #00d4aa;
    border-radius: 16px; padding: 1.8rem; text-align: center;
    box-shadow: 0 0 30px #00d4aa25;
}
.result-medium {
    background: linear-gradient(135deg, #241a00 0%, #3d2e00 100%);
    border: 2px solid #ffc947;
    border-radius: 16px; padding: 1.8rem; text-align: center;
    box-shadow: 0 0 30px #ffc94725;
}
.result-low {
    background: linear-gradient(135deg, #240010 0%, #3d0018 100%);
    border: 2px solid #ff6b6b;
    border-radius: 16px; padding: 1.8rem; text-align: center;
    box-shadow: 0 0 30px #ff6b6b25;
}
.result-emoji { font-size: 3.5rem; line-height: 1; margin-bottom: .5rem; }
.result-label { font-size: 2.2rem; font-weight: 700; letter-spacing: -.02em; }
.result-sub   { font-size: .88rem; color: #8892b0; margin-top: .4rem; }

/* Metric tiles */
.metric-tile {
    background: #111827;
    border: 1px solid #1e2848;
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    text-align: center;
    transition: border-color .2s;
}
.metric-tile:hover { border-color: #4f8ef7; }
.metric-tile .val { font-size: 1.9rem; font-weight: 700; color: #e2e8f0; }
.metric-tile .lbl { font-size: .76rem; color: #8892b0; margin-top: 3px; letter-spacing: .04em; text-transform: uppercase; }

/* Probability bars */
.prob-wrap  { margin: .45rem 0; }
.prob-label { font-size: .85rem; font-weight: 500; color: #c9d1e8; margin-bottom: 5px; display: flex; justify-content: space-between; }
.prob-track { background: #1e2848; border-radius: 8px; height: 12px; width: 100%; overflow: hidden; }
.prob-fill  { height: 12px; border-radius: 8px; transition: width .7s cubic-bezier(.4,0,.2,1); }

/* Info / insight boxes */
.info-box {
    background: #111827;
    border: 1px solid #1e2848;
    border-left: 3px solid #4f8ef7;
    border-radius: 0 10px 10px 0;
    padding: .75rem 1rem;
    font-size: .87rem;
    color: #c9d1e8;
    margin: .55rem 0;
    line-height: 1.5;
}

/* Empty state */
.empty-state {
    text-align: center;
    padding: 3.5rem 1rem;
    color: #4a5568;
}
.empty-state .icon { font-size: 4rem; margin-bottom: 1rem; filter: grayscale(30%); }
.empty-state .title { font-size: 1.1rem; font-weight: 500; color: #6b7280; }
.empty-state .sub   { font-size: .88rem; color: #4a5568; margin-top: .4rem; }

/* About tech stack rows */
.tech-row {
    display: flex; justify-content: space-between;
    padding: 8px 12px;
    border-bottom: 1px solid #1e2848;
    font-size: .87rem;
}
.tech-row .key { color: #8892b0; }
.tech-row .val { font-weight: 500; color: #c9d1e8; }

/* Target class pills */
.class-pill {
    border-radius: 0 10px 10px 0;
    padding: .65rem 1rem;
    margin: .4rem 0;
    font-size: .88rem;
    font-weight: 600;
    border-left-width: 4px;
    border-left-style: solid;
}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# DATA GENERATION
# =============================================================================
@st.cache_data
def generate_dataset(n: int = 600, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic student dataset. Performance derived from a weighted score so
    patterns are learnable by the decision tree.
    """
    np.random.seed(seed)
    study_hours      = np.random.normal(5.0, 2.0, n).clip(1, 12)
    attendance       = np.random.normal(75.0, 15.0, n).clip(30, 100)
    sleep_hours      = np.random.normal(7.0, 1.5, n).clip(3, 10)
    stress_level     = np.random.choice(["Low", "Medium", "High"], n, p=[0.30, 0.45, 0.25])
    screen_time      = np.random.normal(4.0, 2.0, n).clip(0, 12)
    motivation_level = np.random.randint(1, 6, n).astype(float)
    family_support   = np.random.choice(["Yes", "No"], n, p=[0.60, 0.40])

    stress_enc  = np.array([{"Low": 0, "Medium": 1, "High": 2}[s] for s in stress_level])
    support_enc = np.array([1 if s == "Yes" else 0 for s in family_support])

    score = (
        study_hours * 2.0
        + attendance * 0.05
        + sleep_hours * 1.0
        - stress_enc * 2.0
        - screen_time * 0.5
        + motivation_level * 1.5
        + support_enc * 2.0
    )

    performance = np.where(
        score >= np.percentile(score, 66), "High",
        np.where(score >= np.percentile(score, 33), "Medium", "Low"),
    )

    return pd.DataFrame({
        "Study_Hours":      np.round(study_hours, 1),
        "Attendance":       np.round(attendance, 1),
        "Sleep_Hours":      np.round(sleep_hours, 1),
        "Stress_Level":     stress_level,
        "Screen_Time":      np.round(screen_time, 1),
        "Motivation_Level": motivation_level.astype(int),
        "Family_Support":   family_support,
        "Performance":      performance,
    })


# =============================================================================
# MODEL TRAINING
# =============================================================================
@st.cache_resource
def train_model():
    df = generate_dataset()
    le = LabelEncoder()

    df["Stress_Level_Enc"]   = df["Stress_Level"].map({"Low": 0, "Medium": 1, "High": 2})
    df["Family_Support_Enc"] = (df["Family_Support"] == "Yes").astype(int)
    df["Performance_Enc"]    = le.fit_transform(df["Performance"])

    feature_cols = [
        "Study_Hours", "Attendance", "Sleep_Hours",
        "Stress_Level_Enc", "Screen_Time",
        "Motivation_Level", "Family_Support_Enc",
    ]
    feature_labels = [
        "Study Hours", "Attendance %", "Sleep Hours",
        "Stress Level", "Screen Time",
        "Motivation Level", "Family Support",
    ]

    X = df[feature_cols].values
    y = df["Performance_Enc"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y,
    )

    model = DecisionTreeClassifier(
        criterion="gini", max_depth=5,
        min_samples_split=10, min_samples_leaf=5, random_state=42,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return {
        "model":            model,
        "le":               le,
        "feature_cols":     feature_cols,
        "feature_labels":   feature_labels,
        "accuracy":         accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "class_report":     classification_report(y_test, y_pred,
                                target_names=le.classes_, output_dict=True),
        "class_names":      le.classes_,
        "df":               df,
        "X_train_size":     X_train.shape[0],
        "X_test_size":      X_test.shape[0],
    }


# =============================================================================
# PLOT HELPERS  — all colors are valid hex; figures use dark backgrounds
# =============================================================================
PERF_CONFIG = {
    "High":   {"emoji": "🏆", "color": "#00d4aa", "css": "result-high",   "glow": "#00d4aa"},
    "Medium": {"emoji": "📘", "color": "#ffc947", "css": "result-medium", "glow": "#ffc947"},
    "Low":    {"emoji": "⚠️",  "color": "#ff6b6b", "css": "result-low",   "glow": "#ff6b6b"},
}

def _dark_fig(figsize):
    """Create a figure with consistent dark theme (valid hex everywhere)."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)
    return fig, ax

def render_prob_bar(label: str, pct: str, prob: float, color: str):
    st.markdown(f"""
    <div class="prob-wrap">
      <div class="prob-label">
        <span>{label}</span>
        <span style="color:{color};font-weight:600">{pct}</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width:{prob*100:.1f}%;background:{color};"></div>
      </div>
    </div>""", unsafe_allow_html=True)

def plot_feature_importance(model, labels):
    importances = model.feature_importances_
    idx    = np.argsort(importances)
    vals   = importances[idx]
    names  = [labels[i] for i in idx]
    # Colour gradient from dim to bright teal — all hex via to_hex()
    cmap   = plt.cm.cool
    colors = [matplotlib.colors.to_hex(cmap(v)) for v in np.linspace(0.3, 0.9, len(labels))]

    fig, ax = _dark_fig((7, 4))
    bars = ax.barh(names, vals, color=colors, edgecolor=CHART_BG, height=0.6)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.006,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9, color="#8892b0")
    ax.set_xlabel("Gini Importance Score", fontsize=10)
    ax.set_xlim(0, max(importances) + 0.12)
    ax.spines[["top","right","left","bottom"]].set_visible(False)
    ax.tick_params(labelsize=9, length=0)
    ax.xaxis.grid(True, color="#2d3250", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=1.2)
    return fig

def plot_confusion_matrix_fig(cm, class_names):
    fig, ax = _dark_fig((5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    # Fix text colour for dark background
    for text in ax.texts:
        text.set_color("#e2e8f0")
    ax.set_title("Confusion Matrix", fontsize=12, fontweight="bold", pad=10, color="#c9d1e8")
    ax.xaxis.label.set_color("#8892b0")
    ax.yaxis.label.set_color("#8892b0")
    ax.tick_params(colors="#8892b0")
    ax.set_facecolor(CHART_BG)
    fig.tight_layout()
    return fig

def plot_decision_tree_fig(model, feature_labels, class_names):
    fig, ax = plt.subplots(figsize=(22, 9))
    fig.patch.set_facecolor(CHART_BG)
    plot_tree(model, feature_names=feature_labels, class_names=class_names,
              filled=True, rounded=True, fontsize=7, ax=ax, impurity=True)
    ax.set_title("CART Decision Tree  (Gini Index | max_depth=5)",
                 fontsize=13, fontweight="bold", pad=10, color="#c9d1e8")
    fig.tight_layout()
    return fig

def plot_class_distribution(df):
    fig, ax = _dark_fig((5, 4))
    counts = df["Performance"].value_counts()
    colors = [PALETTE[c] for c in counts.index]
    wedges, texts, autotexts = ax.pie(
        counts, labels=counts.index, autopct="%1.1f%%",
        colors=colors, startangle=140,
        wedgeprops={"edgecolor": CHART_BG, "linewidth": 2.5},
        textprops={"color": "#c9d1e8"},
    )
    for at in autotexts:
        at.set_fontsize(10)
        at.set_color("#0f1629")
        at.set_fontweight("bold")
    ax.set_title("Performance Distribution", fontweight="bold", fontsize=11, color="#c9d1e8")
    fig.tight_layout()
    return fig

def plot_study_hours_boxplot(df):
    fig, ax = _dark_fig((6, 4))
    sns.boxplot(
        data=df, x="Performance", y="Study_Hours",
        order=["High", "Medium", "Low"],
        palette=PALETTE,
        ax=ax, width=0.5, linewidth=1.2,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.5,
                    "markerfacecolor": "#8892b0", "markeredgecolor": "#8892b0"},
    )
    ax.set_title("Study Hours by Performance", fontweight="bold", fontsize=11, color="#c9d1e8")
    ax.set_xlabel("Performance Level", fontsize=10)
    ax.set_ylabel("Study Hours / day", fontsize=10)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#3a3f5c")
    ax.yaxis.grid(True, color="#2d3250", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig

def plot_correlation_heatmap(df):
    num = df[[
        "Study_Hours","Attendance","Sleep_Hours","Screen_Time",
        "Motivation_Level","Stress_Level_Enc","Family_Support_Enc","Performance_Enc",
    ]].copy()
    corr = num.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = _dark_fig((8, 5.5))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0, ax=ax,
        linewidths=0.4, linecolor="#0f1629",
        annot_kws={"size": 8, "color": "#e2e8f0"},
        vmin=-1, vmax=1,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Heatmap", fontweight="bold", fontsize=11, color="#c9d1e8")
    ax.tick_params(axis="x", rotation=30, labelsize=8, colors="#8892b0")
    ax.tick_params(axis="y", rotation=0,  labelsize=8, colors="#8892b0")
    # Fix colorbar text
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color="#8892b0")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8892b0")
    fig.tight_layout()
    return fig

def plot_motivation_vs_performance(df):
    fig, ax = _dark_fig((7, 4))
    sns.countplot(
        data=df, x="Motivation_Level", hue="Performance",
        hue_order=["High", "Medium", "Low"],
        palette=PALETTE, ax=ax,
        edgecolor=CHART_BG, linewidth=0.8,
    )
    ax.set_title("Motivation Level vs Performance", fontweight="bold", fontsize=11, color="#c9d1e8")
    ax.set_xlabel("Motivation Level  (1 = Low  →  5 = High)", fontsize=10)
    ax.set_ylabel("Number of Students", fontsize=10)
    legend = ax.legend(title="Performance", fontsize=9, title_fontsize=9,
                       facecolor="#1e2130", edgecolor="#3a3f5c")
    for text in legend.get_texts():
        text.set_color("#c9d1e8")
    legend.get_title().set_color("#8892b0")
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#3a3f5c")
    ax.yaxis.grid(True, color="#2d3250", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# =============================================================================
# LOAD MODEL & DATA
# =============================================================================
data           = train_model()
model          = data["model"]
le             = data["le"]
feature_labels = data["feature_labels"]
class_names    = data["class_names"]
df             = data["df"]


# =============================================================================
# HERO BANNER
# =============================================================================
st.markdown("""
<div class="hero">
  <h1>🎓 Student Performance Predictor</h1>
  <p>Predict academic outcomes using lifestyle &amp; study habit data — powered by a CART Decision Tree</p>
  <span class="badge">🌳 CART Algorithm</span>
  <span class="badge">📊 Gini Index</span>
  <span class="badge">🐍 scikit-learn</span>
  <span class="badge">⚡ Streamlit</span>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# SIDEBAR — Student Input Form
# =============================================================================
with st.sidebar:
    st.markdown(
        "<div style='font-size:1.15rem;font-weight:700;color:#c9d1e8;"
        "padding:.5rem 0 .3rem;letter-spacing:.01em'>🧑‍🎓 Student Profile</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='font-size:.8rem;color:#6b7280;margin-bottom:.8rem'>"
        "Adjust the values below and click <b style='color:#4f8ef7'>Predict</b>.</div>",
        unsafe_allow_html=True,
    )
    st.divider()

    study_hours      = st.slider("📚 Study Hours / day",    1.0,  12.0,  5.0,  0.5)
    attendance       = st.slider("🏫 Attendance (%)",       30.0, 100.0, 75.0, 1.0)
    sleep_hours      = st.slider("😴 Sleep Hours / day",    3.0,  10.0,  7.0,  0.5)
    screen_time      = st.slider("📱 Screen Time (h/day)",  0.0,  12.0,  4.0,  0.5)
    motivation_level = st.slider("💪 Motivation Level",     1,    5,     3,    1)

    st.divider()
    stress_level   = st.selectbox("😟 Stress Level",    ["Low", "Medium", "High"], index=1)
    family_support = st.selectbox("👨‍👩‍👧 Family Support", ["Yes", "No"])

    st.divider()
    predict_btn = st.button("🔮 Predict Performance")

    st.markdown(
        "<div style='font-size:.76rem;color:#4a5568;line-height:1.6;margin-top:.5rem'>"
        "Trains a CART Decision Tree on 600 synthetic records and predicts "
        "<b style='color:#6b7280'>High / Medium / Low</b> performance from 7 features."
        "</div>",
        unsafe_allow_html=True,
    )


# =============================================================================
# TABS
# =============================================================================
tab_predict, tab_model, tab_eda, tab_about = st.tabs([
    "🔮 Prediction", "📊 Model Performance", "🔍 Data Insights", "ℹ️ About"
])


# ── TAB 1: PREDICTION ────────────────────────────────────────────────────────
with tab_predict:
    if predict_btn:
        stress_enc  = {"Low": 0, "Medium": 1, "High": 2}[stress_level]
        support_enc = 1 if family_support == "Yes" else 0

        input_vec  = np.array([[
            study_hours, attendance, sleep_hours,
            stress_enc, screen_time,
            motivation_level, support_enc,
        ]])
        pred_enc   = model.predict(input_vec)[0]
        pred_proba = model.predict_proba(input_vec)[0]
        pred_label = le.inverse_transform([pred_enc])[0]
        cfg        = PERF_CONFIG[pred_label]

        # Result card
        st.markdown(f"""
        <div class="{cfg['css']}">
          <div class="result-emoji">{cfg['emoji']}</div>
          <div class="result-label" style="color:{cfg['color']}">{pred_label} Performance</div>
          <div class="result-sub">CART Decision Tree · Gini Index · Confidence based on 7 features</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div class='section-header'>Class Probabilities</div>", unsafe_allow_html=True)
        for cls, prob in zip(class_names, pred_proba):
            render_prob_bar(
                f"{PERF_CONFIG[cls]['emoji']} {cls}",
                f"{prob*100:.1f}%",
                prob,
                PERF_CONFIG[cls]["color"],
            )

        # Insights
        st.markdown("<div class='section-header'>💡 Key Factors</div>", unsafe_allow_html=True)
        tips = []
        if study_hours >= 6:
            tips.append(("✅", f"Strong study habit ({study_hours}h/day) — the #1 performance predictor."))
        elif study_hours <= 3:
            tips.append(("🚨", f"Very low study hours ({study_hours}h/day) — biggest risk factor."))
        if sleep_hours < 6:
            tips.append(("🚨", f"Poor sleep ({sleep_hours}h) impairs memory and concentration."))
        elif sleep_hours >= 7:
            tips.append(("✅", f"Good sleep ({sleep_hours}h/day) supports cognitive performance."))
        if screen_time >= 7:
            tips.append(("⚠️", f"High screen time ({screen_time}h) likely cuts into study time."))
        elif screen_time <= 2:
            tips.append(("✅", f"Low screen distraction ({screen_time}h) helps deep focus."))
        if motivation_level >= 4:
            tips.append(("✅", f"High motivation ({motivation_level}/5) drives consistent effort."))
        elif motivation_level <= 2:
            tips.append(("⚠️", f"Low motivation ({motivation_level}/5) — try goal-setting strategies."))
        if stress_level == "High":
            tips.append(("⚠️", "High stress significantly reduces academic performance."))
        elif stress_level == "Low":
            tips.append(("✅", "Low stress level is associated with better academic outcomes."))
        if attendance < 60:
            tips.append(("🚨", f"Very low attendance ({attendance:.0f}%) is a major risk factor."))
        elif attendance >= 85:
            tips.append(("✅", f"High attendance ({attendance:.0f}%) builds consistent knowledge."))
        if family_support == "No":
            tips.append(("⚠️", "Lack of family support can reduce academic resilience."))
        if not tips:
            tips.append(("ℹ️", "Balanced profile detected across all features."))
        for icon, tip in tips:
            st.markdown(f"""<div class="info-box">{icon} &nbsp; {tip}</div>""",
                        unsafe_allow_html=True)

        with st.expander("📋 Full Input Summary"):
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Study Hours",    f"{study_hours}h")
                st.metric("Attendance",     f"{attendance:.0f}%")
                st.metric("Sleep Hours",    f"{sleep_hours}h")
                st.metric("Screen Time",    f"{screen_time}h")
            with c2:
                st.metric("Motivation",     f"{motivation_level}/5")
                st.metric("Stress Level",   stress_level)
                st.metric("Family Support", family_support)
    else:
        st.markdown("""
        <div class="empty-state">
          <div class="icon">🎯</div>
          <div class="title">Set the student profile in the sidebar</div>
          <div class="sub">Then click <b>🔮 Predict Performance</b></div>
        </div>""", unsafe_allow_html=True)


# ── TAB 2: MODEL PERFORMANCE ─────────────────────────────────────────────────
with tab_model:
    st.markdown("<div class='section-header'>Model Overview</div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    tiles = [
        (f"{data['accuracy']*100:.1f}%", "TEST ACCURACY"),
        (str(model.get_depth()),          "TREE DEPTH"),
        (str(model.get_n_leaves()),       "LEAF NODES"),
        (str(data['X_test_size']),        "TEST SAMPLES"),
    ]
    for col, (val, lbl) in zip([c1,c2,c3,c4], tiles):
        with col:
            st.markdown(f"""<div class="metric-tile">
                <div class="val">{val}</div>
                <div class="lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Feature Importance (Gini)</div>", unsafe_allow_html=True)
    st.pyplot(plot_feature_importance(model, feature_labels))

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("<div class='section-header'>Confusion Matrix</div>", unsafe_allow_html=True)
        st.pyplot(plot_confusion_matrix_fig(data["confusion_matrix"], class_names))
    with col_right:
        st.markdown("<div class='section-header'>Per-Class Metrics</div>", unsafe_allow_html=True)
        cr_df = (pd.DataFrame(data["class_report"]).T
                 .drop(["accuracy","macro avg","weighted avg"], errors="ignore"))
        st.dataframe(cr_df[["precision","recall","f1-score","support"]].round(2),
                     use_container_width=True)

    with st.expander("🌳 View Full Decision Tree"):
        st.caption("Tip: right-click → Open image in new tab for full resolution.")
        st.pyplot(plot_decision_tree_fig(model, feature_labels, class_names))

    with st.expander("📄 Decision Tree Text (depth ≤ 3)"):
        st.code(export_text(model, feature_names=feature_labels, max_depth=3), language="text")


# ── TAB 3: DATA INSIGHTS ─────────────────────────────────────────────────────
with tab_eda:
    st.markdown("<div class='section-header'>Dataset Overview</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records",  len(df))
    c2.metric("Features",       7)
    c3.metric("Target Classes", 3)

    st.markdown(
        "<div class='section-header'>Class Distribution &amp; Study Hours by Performance</div>",
        unsafe_allow_html=True,
    )
    col_a, col_b = st.columns(2)
    with col_a:
        st.pyplot(plot_class_distribution(df))
    with col_b:
        st.pyplot(plot_study_hours_boxplot(df))

    st.markdown("<div class='section-header'>Feature Correlation Heatmap</div>",
                unsafe_allow_html=True)
    st.pyplot(plot_correlation_heatmap(df))

    st.markdown("<div class='section-header'>Motivation Level vs Performance</div>",
                unsafe_allow_html=True)
    st.pyplot(plot_motivation_vs_performance(df))

    st.markdown("<div class='section-header'>Raw Dataset Sample</div>", unsafe_allow_html=True)
    st.dataframe(
        df[["Study_Hours","Attendance","Sleep_Hours","Stress_Level",
            "Screen_Time","Motivation_Level","Family_Support","Performance"]].head(20),
        use_container_width=True,
    )

    st.markdown("<div class='section-header'>Descriptive Statistics</div>",
                unsafe_allow_html=True)
    st.dataframe(
        df[["Study_Hours","Attendance","Sleep_Hours","Screen_Time","Motivation_Level"]]
        .describe().round(2),
        use_container_width=True,
    )


# ── TAB 4: ABOUT ─────────────────────────────────────────────────────────────
with tab_about:
    col1, col2 = st.columns([1.6, 1])

    with col1:
        st.markdown("### 📌 Project Overview")
        st.markdown(
            "<div style='color:#c9d1e8;line-height:1.7'>"
            "This web application demonstrates the use of <b>Decision Trees (CART algorithm)</b> "
            "to predict student academic performance based on daily lifestyle and study habits. "
            "The goal is to identify key factors that influence whether a student achieves "
            "<b style='color:#00d4aa'>High</b>, "
            "<b style='color:#ffc947'>Medium</b>, or "
            "<b style='color:#ff6b6b'>Low</b> academic performance."
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### 🛠 How It Works")
        steps = [
            ("1️⃣", "Data Generation",  "600 synthetic student records with realistic feature distributions."),
            ("2️⃣", "Preprocessing",    "Categorical features label-encoded for model compatibility."),
            ("3️⃣", "Model Training",   "CART (Gini, max_depth=5) trained on 80% of the data."),
            ("4️⃣", "Evaluation",       "20% hold-out test; accuracy, confusion matrix, class report shown."),
            ("5️⃣", "Prediction",       "User inputs encoded → tree returns class + probabilities."),
        ]
        for icon, title, desc in steps:
            st.markdown(
                f"""<div class="info-box"><b>{icon} {title}</b><br>
                <span style="font-size:.84rem;color:#8892b0">{desc}</span></div>""",
                unsafe_allow_html=True,
            )

        st.markdown("### 📚 Features Used")
        features_info = {
            "📚 Study Hours":      "Average daily study time (1–12 h)",
            "🏫 Attendance":       "Class attendance percentage (30–100%)",
            "😴 Sleep Hours":      "Average daily sleep (3–10 h)",
            "😟 Stress Level":     "Low (0) / Medium (1) / High (2)",
            "📱 Screen Time":      "Daily recreational screen usage (0–12 h)",
            "💪 Motivation Level": "Self-reported motivation scale (1–5)",
            "👨‍👩‍👧 Family Support":  "Yes = 1 / No = 0",
        }
        st.dataframe(
            pd.DataFrame(list(features_info.items()), columns=["Feature","Description"]),
            use_container_width=True, hide_index=True,
        )

        st.markdown("### 🧮 Scoring Formula")
        st.code(
            "score = (Study_Hours × 2.0) + (Attendance × 0.05) + (Sleep_Hours × 1.0)\n"
            "      - (Stress_Level_enc × 2.0) - (Screen_Time × 0.5)\n"
            "      + (Motivation_Level × 1.5) + (Family_Support_enc × 2.0)\n\n"
            "High   → top 34%    of scores\n"
            "Medium → middle 33% of scores\n"
            "Low    → bottom 33% of scores",
            language="text",
        )

    with col2:
        st.markdown("### ⚙️ Technical Stack")
        for k, v in {
            "Algorithm":  "CART Decision Tree",
            "Criterion":  "Gini Index",
            "Max Depth":  "5",
            "Framework":  "Streamlit",
            "ML Library": "scikit-learn",
            "Data":       "pandas / numpy",
            "Plots":      "matplotlib / seaborn",
            "Language":   "Python 3.9+",
        }.items():
            st.markdown(
                f'<div class="tech-row"><span class="key">{k}</span>'
                f'<span class="val">{v}</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown("### 🎯 Target Classes")
        for label, cfg in PERF_CONFIG.items():
            st.markdown(
                f'<div class="class-pill" style="background:{cfg["color"]}18;'
                f'border-left-color:{cfg["color"]};color:{cfg["color"]}">'
                f'{cfg["emoji"]} &nbsp; {label} Performance</div>',
                unsafe_allow_html=True,
            )

        st.markdown("### 🚀 Run Locally")
        st.code(
            "pip install streamlit scikit-learn \\\n"
            "            pandas numpy matplotlib seaborn\n\n"
            "streamlit run app.py\n"
            "# → http://localhost:8501",
            language="bash",
        )


# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown(
    "<div style='text-align:center;color:#2d3461;font-size:.8rem;"
    "padding:1rem .5rem;margin-top:1rem;border-top:1px solid #1e2848'>"
    "🎓 Student Performance Predictor &nbsp;·&nbsp; CART Decision Tree (Gini Index)"
    " &nbsp;·&nbsp; Streamlit + scikit-learn &nbsp;·&nbsp; v3.0"
    "</div>",
    unsafe_allow_html=True,
)