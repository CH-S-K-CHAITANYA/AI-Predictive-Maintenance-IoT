#!/usr/bin/env python3
# app.py
# ─────────────────────────────────────────────────────────────────────────────
#  AI-Powered Predictive Maintenance System — Streamlit Dashboard
#  Run: streamlit run app.py
# ─────────────────────────────────────────────────────────────────────────────

import os
import io
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import joblib
import streamlit as st
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, auc
)

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PredictiveMaint.AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — industrial dark-panel aesthetic ───────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* App background */
.stApp { background: #0d1117; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #21262d;
}
[data-testid="stSidebar"] .stRadio label {
    color: #8b949e !important;
    font-size: 13px;
    font-family: 'IBM Plex Mono', monospace;
}
[data-testid="stSidebar"] .stRadio [aria-checked="true"] + div label {
    color: #58a6ff !important;
}

/* Headings */
h1, h2, h3 { font-family: 'IBM Plex Sans', sans-serif !important; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 16px 20px;
}
[data-testid="metric-container"] label {
    color: #8b949e !important;
    font-size: 11px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e6edf3 !important;
    font-size: 28px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
}

/* Dataframes */
[data-testid="stDataFrame"] { border: 1px solid #21262d; border-radius: 8px; }

/* Buttons */
.stButton > button {
    background: #238636;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 14px;
    font-weight: 600;
    padding: 10px 24px;
    transition: background 0.2s;
}
.stButton > button:hover { background: #2ea043; border: none; }

/* Alert boxes */
.alert-high {
    background: #3d1a1a; border: 1px solid #f85149;
    border-left: 4px solid #f85149;
    border-radius: 8px; padding: 14px 18px;
    color: #ffa198; font-family: 'IBM Plex Mono', monospace;
    font-size: 13px; margin: 6px 0;
}
.alert-moderate {
    background: #2d2408; border: 1px solid #d29922;
    border-left: 4px solid #d29922;
    border-radius: 8px; padding: 14px 18px;
    color: #e3b341; font-family: 'IBM Plex Mono', monospace;
    font-size: 13px; margin: 6px 0;
}
.alert-normal {
    background: #0d2c1a; border: 1px solid #238636;
    border-left: 4px solid #238636;
    border-radius: 8px; padding: 14px 18px;
    color: #3fb950; font-family: 'IBM Plex Mono', monospace;
    font-size: 13px; margin: 6px 0;
}

/* Section cards */
.section-card {
    background: #161b22; border: 1px solid #21262d;
    border-radius: 10px; padding: 20px 24px; margin: 12px 0;
}

/* Code badge */
.badge {
    display: inline-block; background: #21262d;
    color: #58a6ff; border-radius: 4px;
    padding: 2px 8px; font-family: 'IBM Plex Mono', monospace;
    font-size: 11px; margin: 2px;
}

/* Progress bar */
.stProgress > div > div { background: #238636; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { border-bottom: 1px solid #21262d; }
.stTabs [data-baseweb="tab"] {
    color: #8b949e;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
}
.stTabs [aria-selected="true"] {
    color: #58a6ff !important;
    border-bottom: 2px solid #58a6ff !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    border: 1px dashed #21262d; border-radius: 8px;
}

/* Selectbox */
.stSelectbox label, .stSlider label {
    color: #8b949e !important; font-size: 12px !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

/* Top header bar */
.top-header {
    background: #161b22;
    border-bottom: 1px solid #21262d;
    padding: 16px 0 14px 0;
    margin-bottom: 24px;
}
</style>
""", unsafe_allow_html=True)


# ── Matplotlib dark style ─────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#161b22',
    'axes.facecolor':   '#0d1117',
    'axes.edgecolor':   '#21262d',
    'axes.labelcolor':  '#8b949e',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'text.color':       '#e6edf3',
    'grid.color':       '#21262d',
    'grid.linewidth':   0.5,
    'axes.grid':        True,
    'figure.dpi':       120,
    'font.family':      'monospace',
})

COLORS = {'normal': '#238636', 'failure': '#f85149', 'accent': '#58a6ff',
          'warning': '#d29922', 'purple': '#bc8cff', 'teal': '#39d353'}


# ── Helper: figure → bytes ────────────────────────────────────────────────────
def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf


# ── Data loading (cached) ─────────────────────────────────────────────────────
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    from src.preprocess import load_and_preprocess
    from src.features import engineer_features
    df = load_and_preprocess(path)
    df = engineer_features(df)
    return df


@st.cache_resource
def run_training(df: pd.DataFrame):
    from src.preprocess import normalize_features
    from src.train import train_model
    df_norm, scaler = normalize_features(df.copy())
    model, X_test, y_test, feat_names = train_model(df_norm)
    return model, X_test, y_test, feat_names, df_norm


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 0 0 20px 0;'>
        <div style='font-family:"IBM Plex Mono",monospace; font-size:18px;
                    color:#e6edf3; font-weight:600; letter-spacing:0.02em;'>
            ⚙ PredictiveMaint
        </div>
        <div style='font-size:11px; color:#58a6ff; font-family:"IBM Plex Mono",monospace;
                    margin-top:2px;'>AI · IoT · Industry 4.0</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        ["🏠  Dashboard", "📊  Data Explorer", "🧠  Model Training",
         "🚨  Predictions & Alerts", "📈  Analytics", "🔬  Single Inference"],
        label_visibility="visible"
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:11px; color:#8b949e; font-family:"IBM Plex Mono",monospace;
                line-height:1.8;'>
        DATASET<br>
        <span style='color:#58a6ff;'>AI4I 2020 — UCI</span><br><br>
        MODEL<br>
        <span style='color:#58a6ff;'>XGBoost Classifier</span><br><br>
        STACK<br>
        <span style='color:#58a6ff;'>sklearn · shap · pandas</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    data_path = "data/raw/ai4i2020.csv"
    data_exists = os.path.exists(data_path)

    if data_exists:
        st.success("✅ Dataset loaded")
    else:
        st.error("❌ Dataset missing")
        st.caption("Run: `python src/download_dataset.py`")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Dashboard":

    st.markdown("""
    <div style='margin-bottom:8px;'>
        <span style='font-size:28px; font-weight:700; color:#e6edf3;
                     font-family:"IBM Plex Sans",sans-serif;'>
            Predictive Maintenance Dashboard
        </span>
        <br>
        <span style='font-size:13px; color:#8b949e;
                     font-family:"IBM Plex Mono",monospace;'>
            AI-powered failure prediction · IoT sensor analysis · Real-time alerts
        </span>
    </div>
    """, unsafe_allow_html=True)

    if not data_exists:
        st.warning("⚠️ Dataset not found. Run `python src/download_dataset.py` first.")
        st.stop()

    df = load_data(data_path)

    # ── KPI Row ───────────────────────────────────────────────────────────────
    col1, col2, col3, col4, col5 = st.columns(5)
    total   = len(df)
    fail    = int(df['target'].sum())
    fail_rt = df['target'].mean()
    sensors = 5
    features = len(df.columns) - 1

    col1.metric("Total Records",    f"{total:,}",        "AI4I 2020 Dataset")
    col2.metric("Machine Failures", f"{fail:,}",          f"{fail_rt:.1%} failure rate")
    col3.metric("Healthy Machines", f"{total - fail:,}",  "No failure detected")
    col4.metric("Sensor Channels",  f"{sensors}",         "Temp · Speed · Torque · Wear")
    col5.metric("Feature Count",    f"{features}",        "After engineering")

    st.markdown("---")

    # ── Charts Row ────────────────────────────────────────────────────────────
    left, right = st.columns([1, 2])

    with left:
        st.markdown("**Failure Distribution**")
        fig, ax = plt.subplots(figsize=(4, 3.2))
        counts = [total - fail, fail]
        labels = ['No Failure', 'Failure']
        wedge_props = dict(width=0.55, edgecolor='#0d1117', linewidth=3)
        wedges, texts, autotexts = ax.pie(
            counts, labels=labels, autopct='%1.1f%%',
            colors=[COLORS['normal'], COLORS['failure']],
            wedgeprops=wedge_props, startangle=90,
            textprops={'color': '#e6edf3', 'fontsize': 10}
        )
        for at in autotexts:
            at.set_color('#e6edf3'); at.set_fontsize(9)
        ax.set_title('Class Balance', color='#e6edf3', fontsize=11, pad=10)
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with right:
        st.markdown("**Sensor Overview — Mean by Machine Type**")
        sensor_cols = ['air_temp', 'process_temp', 'rot_speed', 'torque', 'tool_wear']
        sensor_cols = [c for c in sensor_cols if c in df.columns]
        grp = df.groupby('Type')[sensor_cols].mean()
        grp.index = grp.index.map({0: 'Low (L)', 1: 'Medium (M)', 2: 'High (H)'})
        

        fig, ax = plt.subplots(figsize=(8, 3.2))
        x = np.arange(len(sensor_cols))
        w = 0.22
        palette = [COLORS['accent'], COLORS['normal'], COLORS['warning']]
        for i, (idx, row) in enumerate(grp.iterrows()):
            ax.bar(x + i * w, row.values, width=w, label=str(idx),
                   color=palette[i], alpha=0.85, edgecolor='none', linewidth=0)
        ax.set_xticks(x + w)
        ax.set_xticklabels([c.replace('_', '\n') for c in sensor_cols], fontsize=9)
        ax.set_ylabel('Mean Value (normalized)', fontsize=9)
        ax.legend(fontsize=8, loc='upper right')
        ax.set_title('Sensor Means by Machine Type', color='#e6edf3', fontsize=11)
        fig.patch.set_facecolor('#161b22')
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ── Failure by machine type ───────────────────────────────────────────────
    st.markdown("**Failure Rate by Machine Type & Sensor Correlation**")
    c1, c2 = st.columns(2)

    with c1:
        fig, ax = plt.subplots(figsize=(5, 3))
        type_fail = df.groupby('Type')['target'].agg(['sum', 'count'])
        type_fail['rate'] = type_fail['sum'] / type_fail['count'] * 100
        type_labels = {0: 'Low', 1: 'Medium', 2: 'High'}
        bars = ax.bar(
            [type_labels.get(i, i) for i in type_fail.index],
            type_fail['rate'],
            color=[COLORS['accent'], COLORS['warning'], COLORS['failure']],
            edgecolor='none', width=0.5
        )
        for bar, val in zip(bars, type_fail['rate']):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.1, f'{val:.1f}%',
                    ha='center', fontsize=9, color='#e6edf3')
        ax.set_ylabel('Failure Rate (%)', fontsize=9)
        ax.set_title('Failure Rate by Machine Type', color='#e6edf3', fontsize=11)
        fig.patch.set_facecolor('#161b22')
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with c2:
        fig, ax = plt.subplots(figsize=(5, 3))
        num_df = df[sensor_cols + ['target']].select_dtypes(include=np.number)
        corr_target = num_df.corr()['target'].drop('target').sort_values()
        colors = [COLORS['failure'] if v > 0 else COLORS['normal']
                  for v in corr_target.values]
        ax.barh(corr_target.index, corr_target.values, color=colors,
                edgecolor='none', height=0.6)
        ax.axvline(0, color='#8b949e', linewidth=0.8, linestyle='--')
        ax.set_xlabel('Correlation with Failure', fontsize=9)
        ax.set_title('Feature → Failure Correlation', color='#e6edf3', fontsize=11)
        fig.patch.set_facecolor('#161b22')
        st.pyplot(fig, use_container_width=True)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Data Explorer":

    st.markdown("## Data Explorer")

    if not data_exists:
        st.warning("Dataset not found. Run `python src/download_dataset.py`.")
        st.stop()

    df = load_data(data_path)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📋 Raw Data", "📊 Statistics", "🔥 Heatmap", "📦 Distributions"]
    )

    with tab1:
        st.markdown(f"**{len(df):,} records · {len(df.columns)} columns**")
        n = st.slider("Rows to preview", 5, 100, 20)
        show_failures = st.checkbox("Show failures only", False)
        display_df = df[df['target'] == 1] if show_failures else df
        st.dataframe(display_df.head(n), use_container_width=True)

        csv = display_df.to_csv(index=False).encode()
        st.download_button("⬇️ Download CSV", csv, "dataset_preview.csv",
                           "text/csv", use_container_width=True)

    with tab2:
        st.markdown("**Descriptive Statistics**")
        st.dataframe(df.describe().round(4), use_container_width=True)

        c1, c2 = st.columns(2)
        c1.markdown("**Missing Values**")
        miss = df.isnull().sum().rename("Missing").to_frame()
        miss['%'] = (miss['Missing'] / len(df) * 100).round(2)
        c1.dataframe(miss, use_container_width=True)

        c2.markdown("**Data Types**")
        dtypes = df.dtypes.rename("Dtype").to_frame()
        c2.dataframe(dtypes, use_container_width=True)

    with tab3:
        st.markdown("**Feature Correlation Heatmap**")
        num_df = df.select_dtypes(include=np.number)
        corr = num_df.corr()

        fig, ax = plt.subplots(figsize=(10, 7))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
                    cmap='RdYlGn', center=0, vmin=-1, vmax=1,
                    ax=ax, square=True, linewidths=0.3,
                    annot_kws={'size': 8, 'color': '#e6edf3'},
                    cbar_kws={'shrink': 0.8})
        ax.set_title('Correlation Matrix', color='#e6edf3', fontsize=13, pad=12)
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab4:
        sensor_cols = [c for c in ['air_temp', 'process_temp', 'rot_speed',
                                    'torque', 'tool_wear'] if c in df.columns]
        selected = st.selectbox("Select sensor feature", sensor_cols)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        # Distribution
        for cls, color, label in [(0, COLORS['normal'], 'No Failure'),
                                   (1, COLORS['failure'], 'Failure')]:
            axes[0].hist(df[df['target'] == cls][selected],
                         bins=40, alpha=0.65, color=color, label=label,
                         edgecolor='none')
        axes[0].set_xlabel(selected, fontsize=10)
        axes[0].set_ylabel('Count', fontsize=10)
        axes[0].set_title(f'{selected} Distribution by Class', fontsize=11,
                          color='#e6edf3')
        axes[0].legend(fontsize=9)

        # Box plot
        data_0 = df[df['target'] == 0][selected]
        data_1 = df[df['target'] == 1][selected]
        bp = axes[1].boxplot([data_0, data_1], labels=['No Failure', 'Failure'],
                             patch_artist=True,
                             medianprops={'color': '#e6edf3', 'linewidth': 2},
                             flierprops={'marker': 'o', 'markersize': 2,
                                         'alpha': 0.4})
        bp['boxes'][0].set_facecolor(COLORS['accent'])
        bp['boxes'][1].set_facecolor(COLORS['failure'])
        for box in bp['boxes']:
            box.set_alpha(0.7)
        axes[1].set_ylabel(selected, fontsize=10)
        axes[1].set_title('Box Plot Comparison', fontsize=11, color='#e6edf3')

        for ax in axes:
            fig.patch.set_facecolor('#161b22')
            ax.set_facecolor('#0d1117')
        st.pyplot(fig, use_container_width=True)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧠  Model Training":

    st.markdown("## Model Training")

    if not data_exists:
        st.warning("Dataset not found. Run `python src/download_dataset.py`.")
        st.stop()

    st.markdown("""
    <div class="section-card">
        <div style='font-family:"IBM Plex Mono",monospace; font-size:13px; color:#8b949e;
                    line-height:1.9;'>
            Pipeline: <span style='color:#58a6ff;'>RandomForest (baseline)</span> →
            <span style='color:#3fb950;'>XGBoost (final)</span><br>
            Imbalance fix: <span style='color:#d29922;'>scale_pos_weight ≈ 29:1</span><br>
            Validation: <span style='color:#bc8cff;'>5-fold stratified cross-validation</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.markdown("**XGBoost Hyperparameters**")
        n_est = st.slider("n_estimators", 50, 500, 200, 50)
        max_d = st.slider("max_depth", 2, 10, 5)
        lr    = st.select_slider("learning_rate", [0.01, 0.05, 0.1, 0.2], 0.05)
    with col_b:
        st.markdown("**Split Settings**")
        test_size = st.slider("Test split %", 10, 40, 20)
        threshold = st.slider("Alert threshold", 0.3, 0.8, 0.5, 0.05)

    if st.button("🚀  Train Model", use_container_width=True):
        df = load_data(data_path)

        with st.spinner("Preprocessing data..."):
            from src.preprocess import normalize_features
            df_norm, _ = normalize_features(df.copy())

        progress = st.progress(0, text="Splitting dataset...")
        import time
        time.sleep(0.3)

        with st.spinner("Training in progress..."):
            X = df_norm.drop(columns=['target'])
            y = df_norm['target']
            feat_names = list(X.columns)

            from sklearn.model_selection import train_test_split, cross_val_score
            from xgboost import XGBClassifier
            from sklearn.ensemble import RandomForestClassifier

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size/100, random_state=42, stratify=y
            )
            progress.progress(20, text="Training Random Forest baseline...")
            rf = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                        random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train)
            rf_f1 = cross_val_score(rf, X_train, y_train, cv=5, scoring='f1').mean()

            progress.progress(50, text="Training XGBoost model...")
            spw = (y_train == 0).sum() / (y_train == 1).sum()
            xgb = XGBClassifier(
                n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
                random_state=42, eval_metric='logloss', verbosity=0
            )
            xgb.fit(X_train, y_train)
            xgb_f1 = cross_val_score(xgb, X_train, y_train, cv=5, scoring='f1').mean()

            progress.progress(80, text="Saving model...")
            os.makedirs("models", exist_ok=True)
            joblib.dump(xgb, "models/xgb_predictive_model.pkl")
            joblib.dump(feat_names, "models/feature_names.pkl")

            y_pred  = xgb.predict(X_test)
            y_prob  = xgb.predict_proba(X_test)[:, 1]
            progress.progress(100, text="Done!")

        st.success("✅ Model trained and saved to `models/xgb_predictive_model.pkl`")
        st.markdown("---")

        # ── Results ───────────────────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        m1.metric("Accuracy",  f"{accuracy_score(y_test, y_pred):.2%}")
        m2.metric("F1 Score",  f"{f1_score(y_test, y_pred):.4f}")
        m3.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.4f}")
        m4.metric("Recall",    f"{recall_score(y_test, y_pred):.4f}")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Baseline vs Final**")
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(['Random Forest', 'XGBoost'], [rf_f1, xgb_f1],
                   color=[COLORS['accent'], COLORS['normal']],
                   edgecolor='none', width=0.45)
            for i, v in enumerate([rf_f1, xgb_f1]):
                ax.text(i, v + 0.005, f'{v:.4f}', ha='center',
                        fontsize=10, color='#e6edf3')
            ax.set_ylabel('CV F1 Score', fontsize=9)
            ax.set_ylim(0, min(1.05, max(rf_f1, xgb_f1) * 1.2))
            ax.set_title('Model Comparison (5-fold CV F1)', fontsize=11, color='#e6edf3')
            fig.patch.set_facecolor('#161b22')
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with c2:
            st.markdown("**Confusion Matrix**")
            fig, ax = plt.subplots(figsize=(5, 3.5))
            cm = confusion_matrix(y_test, y_pred)
            disp = ConfusionMatrixDisplay(cm, display_labels=['Normal', 'Failure'])
            disp.plot(ax=ax, cmap='Blues', colorbar=False)
            ax.set_title('Confusion Matrix', fontsize=11, color='#e6edf3')
            fig.patch.set_facecolor('#161b22')
            ax.set_facecolor('#0d1117')
            ax.tick_params(colors='#8b949e')
            ax.xaxis.label.set_color('#8b949e')
            ax.yaxis.label.set_color('#8b949e')
            for text in ax.texts:
                text.set_color('#e6edf3')
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Full classification report
        st.markdown("**Classification Report**")
        report = classification_report(y_test, y_pred,
                                       target_names=['No Failure', 'Failure'])
        st.code(report, language="text")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: PREDICTIONS & ALERTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🚨  Predictions & Alerts":

    st.markdown("## Predictions & Alert System")

    if not data_exists:
        st.warning("Dataset not found.")
        st.stop()

    model_path = "models/xgb_predictive_model.pkl"
    if not os.path.exists(model_path):
        st.error("❌ Model not found. Go to **Model Training** page and train first.")
        st.stop()

    df = load_data(data_path)
    from src.preprocess import normalize_features
    df_norm, _ = normalize_features(df.copy())
    feat_names = joblib.load("models/feature_names.pkl")
    model = joblib.load(model_path)

    X = df_norm[feat_names]
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)

    result_df = df.copy()
    result_df['failure_probability'] = np.round(probs, 4)
    result_df['predicted_failure']   = preds
    result_df['alert_level'] = result_df['failure_probability'].apply(
        lambda p: 'HIGH_RISK' if p >= 0.7 else ('MODERATE' if p >= 0.5 else 'NORMAL')
    )

    # ── Summary cards ─────────────────────────────────────────────────────────
    total_records = len(result_df)
    high_risk = int((probs >= 0.70).sum())
    moderate  = int(((probs >= 0.5) & (probs < 0.7)).sum())
    normal    = int((probs < 0.5).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Analyzed",  f"{total_records:,}")
    c2.metric("🔴 High Risk",    f"{high_risk:,}",  f"{high_risk/total_records:.1%}")
    c3.metric("🟡 Moderate",     f"{moderate:,}",   f"{moderate/total_records:.1%}")
    c4.metric("🟢 Normal",       f"{normal:,}",     f"{normal/total_records:.1%}")

    st.markdown("---")

    # ── Alert boxes ───────────────────────────────────────────────────────────
    top5 = result_df.nlargest(5, 'failure_probability')
    st.markdown("**Top Risk Alerts**")
    for _, row in top5.iterrows():
        prob = row['failure_probability']
        lvl  = row['alert_level']
        cls  = 'alert-high' if lvl == 'HIGH_RISK' else 'alert-moderate'
        icon = '🔴' if lvl == 'HIGH_RISK' else '🟡'
        st.markdown(f"""
        <div class="{cls}">
            {icon} &nbsp;<strong>{lvl}</strong> &nbsp;│&nbsp;
            Failure Probability: <strong>{prob:.1%}</strong> &nbsp;│&nbsp;
            Torque: {row.get('torque', 'N/A')} &nbsp;│&nbsp;
            Tool Wear: {row.get('tool_wear', 'N/A')} &nbsp;│&nbsp;
            Power: {row.get('power', 'N/A'):.1f}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Timeline chart ────────────────────────────────────────────────────────
    n_show = st.slider("Records in timeline", 100, min(1000, len(result_df)), 300, 50)
    sample = result_df.head(n_show).copy()
    sample['idx'] = range(len(sample))

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(sample['idx'], sample['failure_probability'],
                    alpha=0.15, color=COLORS['failure'])
    ax.plot(sample['idx'], sample['failure_probability'],
            color=COLORS['accent'], lw=1.5, alpha=0.9)
    ax.axhline(y=0.5, color=COLORS['warning'], linestyle='--', lw=1.2,
               label='Threshold 50%')
    ax.axhline(y=0.7, color=COLORS['failure'], linestyle=':', lw=1.2,
               label='High Risk 70%')

    fail_pts = sample[sample['predicted_failure'] == 1]
    ax.scatter(fail_pts['idx'], fail_pts['failure_probability'],
               color=COLORS['failure'], s=55, zorder=5,
               label='Predicted Failure', marker='v', alpha=0.8)

    ax.set_xlabel('Machine Record Index', fontsize=10)
    ax.set_ylabel('Failure Probability', fontsize=10)
    ax.set_title(f'Failure Prediction Timeline — First {n_show} Records',
                 fontsize=12, color='#e6edf3')
    ax.legend(fontsize=9, loc='upper right')
    ax.set_ylim(-0.05, 1.1)
    fig.patch.set_facecolor('#161b22')
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # ── Filterable alert table ────────────────────────────────────────────────
    st.markdown("**Alert Log Table**")
    filter_level = st.multiselect(
        "Filter by alert level",
        ['HIGH_RISK', 'MODERATE', 'NORMAL'],
        default=['HIGH_RISK', 'MODERATE']
    )
    filtered = result_df[result_df['alert_level'].isin(filter_level)]
    filtered = filtered.sort_values('failure_probability', ascending=False)

    display_cols = [c for c in ['air_temp', 'process_temp', 'rot_speed',
                                 'torque', 'tool_wear', 'failure_probability',
                                 'predicted_failure', 'alert_level']
                    if c in filtered.columns]
    st.dataframe(filtered[display_cols].head(50), use_container_width=True)

    csv = filtered.to_csv(index=False).encode()
    st.download_button("⬇️ Download Alert Log CSV", csv,
                       "alert_log.csv", "text/csv", use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈  Analytics":

    st.markdown("## Model Analytics")

    model_path = "models/xgb_predictive_model.pkl"
    if not os.path.exists(model_path) or not data_exists:
        st.error("Train the model first on the **Model Training** page.")
        st.stop()

    df = load_data(data_path)
    from src.preprocess import normalize_features
    df_norm, _ = normalize_features(df.copy())
    feat_names  = joblib.load("models/feature_names.pkl")
    model = joblib.load(model_path)

    from sklearn.model_selection import train_test_split
    X = df_norm[feat_names]
    y = df_norm['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    tab1, tab2, tab3 = st.tabs(["ROC-AUC Curve", "Feature Importance", "Probability Distribution"])

    with tab1:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(fpr, tpr, color=COLORS['accent'], lw=2.5,
                label=f'XGBoost AUC = {roc_auc:.3f}')
        ax.plot([0, 1], [0, 1], color='#8b949e', lw=1,
                linestyle='--', label='Random (AUC = 0.500)')
        ax.fill_between(fpr, tpr, alpha=0.08, color=COLORS['accent'])
        ax.set_xlabel('False Positive Rate', fontsize=11)
        ax.set_ylabel('True Positive Rate', fontsize=11)
        ax.set_title('ROC-AUC Curve — Failure Prediction', fontsize=13, color='#e6edf3')
        ax.legend(fontsize=11, loc='lower right')
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        fig.patch.set_facecolor('#161b22')
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.metric("ROC-AUC Score", f"{roc_auc:.4f}", "Higher is better (1.0 = perfect)")

    with tab2:
        use_shap = st.checkbox("Use SHAP (slower, more accurate)", value=False)

        if use_shap:
            try:
                import shap
                with st.spinner("Computing SHAP values..."):
                    X_test_df = pd.DataFrame(X_test, columns=feat_names)
                    explainer  = shap.TreeExplainer(model)
                    shap_vals  = explainer.shap_values(X_test_df)

                fig, ax = plt.subplots(figsize=(9, 5))
                shap.summary_plot(shap_vals, X_test_df, show=False, plot_type='bar')
                ax = plt.gca()
                ax.set_title('SHAP Feature Importance', fontsize=12, color='#e6edf3')
                fig.patch.set_facecolor('#161b22')
                st.pyplot(fig, use_container_width=True)
                plt.close()
            except ImportError:
                st.warning("SHAP not installed. Showing native importance.")
                use_shap = False

        if not use_shap:
            importance = model.feature_importances_
            sorted_idx = np.argsort(importance)
            fig, ax = plt.subplots(figsize=(7, 5))
            cmap_colors = plt.cm.Blues(np.linspace(0.4, 0.95, len(feat_names)))
            ax.barh(
                [feat_names[i] for i in sorted_idx],
                [importance[i] for i in sorted_idx],
                color=cmap_colors, edgecolor='none', height=0.6
            )
            ax.set_xlabel('Feature Importance Score', fontsize=10)
            ax.set_title('XGBoost Feature Importance', fontsize=12, color='#e6edf3')
            fig.patch.set_facecolor('#161b22')
            st.pyplot(fig, use_container_width=True)
            plt.close()

    with tab3:
        X_test_df = pd.DataFrame(X_test, columns=feat_names)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(y_prob[y_test == 0], bins=50, alpha=0.65, color=COLORS['normal'],
                label='No Failure (Actual)', edgecolor='none')
        ax.hist(y_prob[y_test == 1], bins=50, alpha=0.65, color=COLORS['failure'],
                label='Failure (Actual)', edgecolor='none')
        ax.axvline(0.5, color='white', ls='--', lw=1.5, label='Threshold 0.5')
        ax.axvline(0.7, color=COLORS['warning'], ls=':', lw=1.5, label='High Risk 0.7')
        ax.set_xlabel('Predicted Failure Probability', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title('Failure Probability Distribution by Actual Class', fontsize=12,
                     color='#e6edf3')
        ax.legend(fontsize=10)
        fig.patch.set_facecolor('#161b22')
        st.pyplot(fig, use_container_width=True)
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: SINGLE INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔬  Single Inference":

    st.markdown("## Live Single-Record Inference")
    st.markdown("""
    <div class="section-card" style='font-size:13px; color:#8b949e;
         font-family:"IBM Plex Mono",monospace;'>
        Simulates real-time IoT edge inference — enter sensor values and get
        an instant failure prediction, exactly as an industrial edge device would.
    </div>
    """, unsafe_allow_html=True)

    model_path = "models/xgb_predictive_model.pkl"
    if not os.path.exists(model_path):
        st.error("Train the model first on the **Model Training** page.")
        st.stop()

    model      = joblib.load(model_path)
    feat_names = joblib.load("models/feature_names.pkl")

    st.markdown("### Enter Sensor Readings")
    c1, c2 = st.columns(2)

    with c1:
        machine_type = st.selectbox("Machine Type",
                                    ["Low Quality (0)", "Medium Quality (1)", "High Quality (2)"])
        mtype = int(machine_type.split("(")[1].replace(")", ""))
        air_temp     = st.slider("Air Temperature (K)",      295.0, 305.0, 300.0, 0.1)
        process_temp = st.slider("Process Temperature (K)",  305.0, 315.0, 310.0, 0.1)
        rot_speed    = st.slider("Rotational Speed (RPM)",   1000,  3000,  1500,  10)

    with c2:
        torque    = st.slider("Torque (Nm)",         3.0, 80.0, 40.0, 0.5)
        tool_wear = st.slider("Tool Wear (minutes)", 0,   250,  100,  1)

        # Compute engineered features
        temp_diff          = process_temp - air_temp
        power              = torque * (rot_speed * 2 * np.pi / 60)
        tool_wear_high     = int(tool_wear > 200)
        speed_torque_ratio = rot_speed / (torque + 1e-5)

        st.markdown("**Auto-computed features:**")
        st.markdown(f"""
        <div style='font-family:"IBM Plex Mono",monospace; font-size:12px;
                    color:#8b949e; line-height:1.9; background:#0d1117;
                    padding:12px; border-radius:6px; border:1px solid #21262d;'>
            temp_diff: <span style='color:#58a6ff;'>{temp_diff:.2f}</span><br>
            power (W): <span style='color:#58a6ff;'>{power:.1f}</span><br>
            tool_wear_high: <span style='color:#{"f85149" if tool_wear_high else "3fb950"};'>
                {tool_wear_high}</span><br>
            speed_torque_ratio: <span style='color:#58a6ff;'>{speed_torque_ratio:.2f}</span>
        </div>
        """, unsafe_allow_html=True)

    if st.button("⚡  Run Inference", use_container_width=True):
        record = {
            'Type': mtype,
            'air_temp': air_temp,
            'process_temp': process_temp,
            'rot_speed': rot_speed,
            'torque': torque,
            'tool_wear': tool_wear,
            'temp_diff': temp_diff,
            'power': power,
            'tool_wear_high': tool_wear_high,
            'speed_torque_ratio': speed_torque_ratio,
        }
        input_df = pd.DataFrame([record])
        # Use only available features
        avail = [f for f in feat_names if f in input_df.columns]
        prob = model.predict_proba(input_df[avail])[0, 1]

        st.markdown("---")
        st.markdown("### Inference Result")

        if prob >= 0.70:
            alert_class = "alert-high"
            icon = "🔴"
            level = "HIGH RISK — Immediate maintenance required"
        elif prob >= 0.50:
            alert_class = "alert-moderate"
            icon = "🟡"
            level = "MODERATE — Schedule maintenance soon"
        else:
            alert_class = "alert-normal"
            icon = "🟢"
            level = "NORMAL — Machine is healthy"

        st.markdown(f"""
        <div class="{alert_class}" style='font-size:16px; padding:20px 24px;'>
            {icon} &nbsp;<strong>{level}</strong>
        </div>
        """, unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Failure Probability", f"{prob:.2%}")
        m2.metric("Predicted Class",     "Failure" if prob >= 0.5 else "No Failure")
        m3.metric("Alert Level",         "HIGH RISK" if prob >= 0.7
                                          else ("MODERATE" if prob >= 0.5 else "NORMAL"))

        # Gauge chart
        fig, ax = plt.subplots(figsize=(5, 2.5))
        bar_color = COLORS['failure'] if prob >= 0.7 else (
                    COLORS['warning'] if prob >= 0.5 else COLORS['normal'])
        ax.barh(['Failure\nProbability'], [prob], color=bar_color,
                height=0.4, edgecolor='none')
        ax.barh(['Failure\nProbability'], [1 - prob], left=[prob],
                color='#21262d', height=0.4, edgecolor='none')
        ax.axvline(0.5, color='white', lw=1.5, ls='--', alpha=0.6)
        ax.axvline(0.7, color=COLORS['failure'], lw=1.5, ls=':', alpha=0.6)
        ax.set_xlim(0, 1)
        ax.set_xlabel('Probability', fontsize=10)
        ax.set_title(f'Prediction Score: {prob:.1%}', fontsize=12, color='#e6edf3')
        ax.text(prob + 0.01, 0, f'{prob:.1%}', va='center', fontsize=10,
                color='#e6edf3', fontweight='bold')
        fig.patch.set_facecolor('#161b22')
        ax.set_facecolor('#161b22')
        st.pyplot(fig, use_container_width=True)
        plt.close()
