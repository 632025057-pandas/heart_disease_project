import os
import base64
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="HeartML | TAS MR446",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# CUSTOM CSS (MENYERUPAI REFERENSI DASHBOARD UKSW MR446)
# ============================================================
st.markdown("""
<style>
    /* Sembunyikan sidebar & rapikan padding atas Streamlit */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        height: 0rem;
        background: transparent;
    }
    html, body, .stApp {
        background-color: #eef2f6;
        color: #1e293b;
        overflow-x: hidden;
    }
    .block-container {
        padding-top: 0rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 3.5rem !important;
        padding-right: 3.5rem !important;
        max-width: 1440px;
    }

    /* Banner Header Biru Tua Full-Width */
    .hero-banner {
        width: 100vw;
        position: relative;
        left: 50%;
        right: 50%;
        margin-left: -50vw;
        margin-right: -50vw;
        background: linear-gradient(135deg, #1b2f48 0%, #233b59 100%);
        color: #ffffff;
        padding: 24px 0;
        border-bottom: 1px solid #16263b;
    }
    .hero-inner {
        max-width: 1328px;
        margin: 0 auto;
        padding: 0 3.5rem;
        display: flex;
        align-items: center;
        gap: 20px;
    }
    .hero-logo {
        width: 68px;
        height: 68px;
        border-radius: 50%;
        background: #ffffff;
        padding: 4px;
        object-fit: contain;
        flex-shrink: 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
    }
    .hero-eyebrow {
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #93c5fd;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 4px 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin: 0;
    }
    .hero-identity {
        display: inline-block;
        margin-top: 8px;
        padding: 4px 12px;
        border-radius: 999px;
        background-color: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(147, 197, 253, 0.35);
        color: #f1f5f9;
        font-size: 0.84rem;
        font-weight: 500;
    }

    /* Bar Navigasi Horizontal Putih (Lebar Otomatis Tanpa Titik-Titik) */
    .st-key-top_nav {
        width: 100vw;
        position: relative;
        left: 50%;
        right: 50%;
        margin-left: -50vw;
        margin-right: -50vw;
        background-color: #ffffff;
        border-bottom: 1px solid #e2e8f0;
        padding: 12px max(3.5rem, calc((100vw - 1328px)/2 + 3.5rem));
        margin-bottom: 24px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .st-key-top_nav [data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 8px !important;
        align-items: center !important;
        justify-content: flex-start !important;
    }
    .st-key-top_nav [data-testid="stColumn"],
    .st-key-top_nav [data-testid="column"] {
        width: auto !important;
        flex: 0 0 auto !important;
        min-width: fit-content !important;
    }
    .st-key-top_nav .stButton {
        width: auto !important;
    }
    .st-key-top_nav button {
        width: auto !important;
        min-width: max-content !important;
        border-radius: 8px !important;
        padding: 0.42rem 0.9rem !important;
        min-height: 36px !important;
        white-space: nowrap !important;
        transition: all 0.15s ease !important;
    }
    .st-key-top_nav button p {
        font-size: 0.88rem !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: unset !important;
        margin: 0 !important;
    }
    .st-key-top_nav button[kind="primary"] {
        background-color: #2f667a !important;
        border: 1px solid #2f667a !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    .st-key-top_nav button[kind="secondary"] {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        color: #334155 !important;
        font-weight: 500 !important;
    }
    .st-key-top_nav button[kind="secondary"]:hover {
        border-color: #2f667a !important;
        color: #2f667a !important;
        background-color: #f8fafc !important;
    }

    /* Kartu KPI (4 Kolom) */
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px 22px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        min-height: 118px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .kpi-value {
        font-size: 1.95rem;
        font-weight: 700;
        color: #2f667a;
        line-height: 1.15;
        margin-bottom: 6px;
    }
    .kpi-label {
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.35;
    }

    /* Kartu Konten Putih Utama */
    .content-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 24px 28px;
        margin-top: 18px;
        margin-bottom: 18px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .content-card h3 {
        color: #0f172a;
        font-size: 1.25rem;
        font-weight: 700;
        margin-top: 0;
        margin-bottom: 12px;
    }
    .content-card h4 {
        color: #0f172a;
        font-size: 1.02rem;
        font-weight: 700;
        margin-top: 18px;
        margin-bottom: 8px;
    }
    .content-card p, .content-card li {
        color: #334155;
        font-size: 0.94rem;
        line-height: 1.6;
    }

    /* Kotak Peringatan Kuning (Disclaimer) */
    .disclaimer-box {
        background-color: #fef7e0;
        border: 1px solid #f5dfa2;
        border-radius: 8px;
        padding: 13px 16px;
        color: #5c4813;
        font-size: 0.92rem;
        margin: 14px 0 18px 0;
    }

    /* Info Box Biru Lembut */
    .soft-info {
        background-color: #f0f7fa;
        border: 1px solid #cbe2eb;
        border-radius: 8px;
        padding: 14px 16px;
        color: #1e3a4c;
        font-size: 0.92rem;
        margin-top: 10px;
    }

    /* Sub-Card Model di Home */
    .model-mini-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2f667a;
        border-radius: 10px;
        padding: 16px 18px;
    }
    .model-mini-card.secondary {
        border-left-color: #16a34a;
    }

    /* Footer */
    .app-footer {
        text-align: center;
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 36px;
        padding-top: 16px;
        border-top: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HELPER LOGO & FORMAT ANGKA
# ============================================================
def get_logo_html():
    valid_exts = (".png", ".jpg", ".jpeg", ".webp")
    candidates = []
    if os.path.isdir("assets"):
        files_in_assets = sorted(os.listdir("assets"))
        candidates += [os.path.join("assets", f) for f in files_in_assets if f.lower().endswith(valid_exts) and ("logo" in f.lower() or "uksw" in f.lower())]
        candidates += [os.path.join("assets", f) for f in files_in_assets if f.lower().endswith(valid_exts)]
    for f in sorted(os.listdir(".")):
        if f.lower().endswith(valid_exts) and ("logo" in f.lower() or "uksw" in f.lower()):
            candidates.append(f)

    for path in candidates:
        if os.path.exists(path):
            with open(path, "rb") as img_file:
                encoded = base64.b64encode(img_file.read()).decode()
            ext = path.lower().split(".")[-1]
            mime = "jpeg" if ext in ("jpg", "jpeg") else ext
            return f'<img src="data:image/{mime};base64,{encoded}" class="hero-logo" alt="Logo UKSW"/>'

    return '<div class="hero-logo" style="display:flex;align-items:center;justify-content:center;font-weight:800;color:#1b2f48;font-size:0.85rem;text-align:center;line-height:1.1;border:2px solid #2f667a;">FSM<br>UKSW</div>'

def fmt_pct_id(val):
    try:
        num = float(val)
        if num <= 1.0:
            num *= 100.0
        return f"{num:.2f}%".replace(".", ",")
    except Exception:
        return str(val)

# ============================================================
# HEADER BANNER
# ============================================================
banner_html = (
    '<div class="hero-banner">'
    '<div class="hero-inner">'
    f'{get_logo_html()}'
    '<div>'
    '<div class="hero-eyebrow">FSM UKSW · S2 SAINS DATA · MR446 MACHINE LEARNING</div>'
    '<div class="hero-title">Heart Disease Machine Learning Research Dashboard</div>'
    '<div class="hero-subtitle">Tugas Akhir Semester (TAS) · dari data, teori, eksperimen hingga aplikasi</div>'
    '<div class="hero-identity">Hana Meisaria Retno Permataliyanti - 6320250057</div>'
    '</div>'
    '</div>'
    '</div>'
)
st.markdown(banner_html, unsafe_allow_html=True)

# ============================================================
# LOAD ARTIFACTS & DATA (CACHING)
# ============================================================
@st.cache_resource
def load_artifacts():
    logreg = joblib.load('artifacts/final_logreg_L2.joblib')

    xgb_clf = XGBClassifier()
    xgb_clf.load_model('artifacts/final_xgboost_tuned.json')

    if os.path.exists('artifacts/xgb_pipeline_meta.joblib'):
        meta_pipe = joblib.load('artifacts/xgb_pipeline_meta.joblib')
        xgb = Pipeline(meta_pipe['pre_steps'] + [(meta_pipe['last_name'], xgb_clf)])
    else:
        xgb = xgb_clf

    kmeans = joblib.load('artifacts/kmeans_model.joblib')
    with open('artifacts/model_metadata.json', 'r') as f:
        meta = json.load(f)
    return logreg, xgb, kmeans, meta

@st.cache_data
def load_data():
    df_raw = pd.read_csv('data/processed.cleveland.csv')
    df_raw['target_bin'] = (df_raw['num'] > 0).astype(int)
    return df_raw

@st.cache_data
def load_model_table():
    csv_path = 'artifacts/supervised_results.csv'
    if os.path.exists(csv_path):
        try:
            df_res = pd.read_csv(csv_path)
            if not df_res.empty:
                return df_res
        except Exception:
            pass
    return pd.DataFrame({
        'Model': ['XGBoost (Tuned)', 'LogReg (L2)', 'SVM (RBF)', 'Random Forest', 'Naive Bayes', 'Decision Tree'],
        'CV F1': [0.8104, 0.7607, 0.7573, 0.7374, 0.7494, 0.7418],
        'Test F1': [0.9153, 0.8852, 0.8571, 0.8571, 0.7042, 0.7119],
        'Test AUC': [0.9459, 0.9600, 0.9459, 0.9502, 0.8355, 0.7884],
        'Overfitting Gap': [0.0787, 0.0660, 0.0750, 0.1727, 0.0058, 0.1339]
    })

try:
    logreg_model, xgb_model, kmeans_model, metadata = load_artifacts()
    df = load_data()
    model_results_df = load_model_table()
except Exception as e:
    st.error(f"Gagal memuat artefak. Pastikan file model ada di folder 'artifacts/'. Error: {e}")
    st.stop()

# ============================================================
# NAVIGASI HORIZONTAL 8 TAB
# ============================================================
TABS = [
    ("home", "1 · Home"),
    ("data", "2 · Data"),
    ("theory", "3 · Theory"),
    ("models", "4 · Models"),
    ("cluster", "5 · PCA & Cluster"),
    ("evaluation", "6 · Evaluation"),
    ("prediction", "7 · Prediction"),
    ("cpmk", "8 · CPMK"),
]

if "active_tab" not in st.session_state:
    st.session_state.active_tab = "home"
with st.container(key="top_nav"):
    nav_cols = st.columns(len(TABS))
    for idx, (tab_key, tab_label) in enumerate(TABS):
        is_active = st.session_state.active_tab == tab_key
        if nav_cols[idx].button(
            tab_label,
            key=f"nav_btn_{tab_key}",
            type="primary" if is_active else "secondary",
            use_container_width=False
        ):
            st.session_state.active_tab = tab_key
            st.rerun()

active_tab = st.session_state.active_tab

# ============================================================
# TAB 1: HOME
# ============================================================
if active_tab == "home":
    n_obs = df.shape[0]
    n_feat = df.shape[1] - 2 if 'num' in df.columns else df.shape[1] - 1
    n_algos = len(model_results_df)
    best_auc_str = fmt_pct_id(metadata['logreg']['test_auc'])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{n_obs}</div>
            <div class="kpi-label">Observasi</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{n_feat}</div>
            <div class="kpi-label">Fitur Klinis</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{n_algos}</div>
            <div class="kpi-label">Algoritma</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{best_auc_str}</div>
            <div class="kpi-label">Test AUC terbaik (LogReg L2)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="content-card">
        <h3>1. Formulasi masalah</h3>
        <p>
            Bagaimana karakteristik klinis dan fisiologis pasien pada dataset <strong>UCI Cleveland Heart Disease</strong>
            dapat digunakan untuk membedakan kelas sehat (0) dan risiko penyakit jantung (1)? Model mana antara
            <em>Explainable Machine Learning</em> (Logistic Regression L2) dan <em>Ensemble</em> (XGBoost Tuned)
            yang menunjukkan generalisasi terbaik, serta bagaimana profil kesalahan klasifikasi dan penjelasan lokalnya?
        </p>
        <div class="disclaimer-box">
            Media pembelajaran, bukan alat diagnosis medis. Data benchmark publik (UCI Cleveland); hasil model tidak boleh digunakan untuk keputusan klinis.
        </div>
        <h4>Pipeline penelitian</h4>
        <p>
            Data &rarr; pembersihan &amp; imputasi KNNImputer &rarr; encoding target biner &rarr; split 80:20 (<em>leakage-safe</em>) &rarr;
            scaling pada data latih &rarr; perbandingan algoritma &rarr; validasi silang &amp; uji Wilcoxon &rarr;
            evaluasi &amp; SHAP &rarr; PCA/K-Means clustering &rarr; tuning &rarr; aplikasi.
        </p>
        <p style="color:#64748b; font-size:0.88rem; margin-bottom:0;">
            Sumber dataset: UCI Cleveland (<code>processed.cleveland.csv</code>, 303 observasi, 13 fitur klinis).
            Seluruh artefak model dan metadata dimuat dari hasil eksperimen notebook penelitian menggunakan protokol bebas kebocoran data.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="content-card"><h3>Ringkasan Arsitektur Dual-Model</h3>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="model-mini-card">
            <div style="font-size:0.8rem;font-weight:700;color:#2f667a;text-transform:uppercase;">Model Primer (Interpretable)</div>
            <div style="font-size:1.05rem;font-weight:700;color:#0f172a;margin:4px 0 8px 0;">{metadata['logreg']['name']}</div>
            <div style="font-size:0.9rem;color:#334155;">
                • Test AUC: <strong>{metadata['logreg']['test_auc']}</strong><br>
                • Test F1: <strong>{metadata['logreg']['test_f1']}</strong><br>
                • Gap Overfitting: <strong>{metadata['logreg']['gap']}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="model-mini-card secondary">
            <div style="font-size:0.8rem;font-weight:700;color:#15803d;text-transform:uppercase;">Model Sekunder (High Performance)</div>
            <div style="font-size:1.05rem;font-weight:700;color:#0f172a;margin:4px 0 8px 0;">{metadata['xgboost']['name']}</div>
            <div style="font-size:0.9rem;color:#334155;">
                • Test AUC: <strong>{metadata['xgboost']['test_auc']}</strong><br>
                • Test F1: <strong>{metadata['xgboost']['test_f1']}</strong><br>
                • Gap Overfitting: <strong>{metadata['xgboost']['gap']}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
        <div class="soft-info">
            <strong>Hasil Uji Wilcoxon (Cross-Validation):</strong>
            p-value = <strong>{metadata['wilcoxon']['p_value']}</strong> ({metadata['wilcoxon']['conclusion']}).
            Kedua model kompetitif secara statistik sehingga digunakan bersama dalam arsitektur <em>Dual-Model</em>.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# TAB 2: DATA
# ============================================================
elif active_tab == "data":
    st.markdown(f"""
    <div class="content-card">
        <h3>2. Eksplorasi &amp; Struktur Dataset</h3>
        <p>
            Dataset UCI Cleveland terdiri dari <strong>{df.shape[0]} observasi</strong> pasien dan
            <strong>{df.shape[1] - 2 if 'num' in df.columns else df.shape[1] - 1} fitur klinis</strong>.
            Variabel target <code>num</code> dikonversi menjadi target biner <code>target_bin</code>
            (<code>0</code> = Tidak Ada Penyakit, <code>1</code> = Risiko Penyakit Jantung).
        </p>
        <div class="soft-info">
            <strong>Penanganan Missing Values:</strong> Terdapat 6 nilai kosong pada fitur <code>ca</code> (4 baris)
            dan <code>thal</code> (2 baris), ditangani menggunakan <code>KNNImputer</code> di dalam pipeline
            <em>leakage-safe</em> (hanya di-fit pada data latih).
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("Pratinjau Data (10 Baris Pertama)")
        st.dataframe(df.head(10), use_container_width=True)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        with st.container(border=True):
            st.subheader("Distribusi Target Biner")
            counts = df['target_bin'].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')
            bars = ax.bar(['Sehat (0)', 'Penyakit Jantung (1)'], counts.values, color=['#2f667a', '#d97706'], width=0.55)
            ax.set_ylabel("Jumlah Pasien")
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 3, f"{int(h)}", ha='center', fontweight='bold')
            st.pyplot(fig)
            plt.close(fig)

    with col_d2:
        with st.container(border=True):
            st.subheader("Korelasi Spearman terhadap Target")
            num_df = df.select_dtypes(include=[np.number]).drop(columns=['num'], errors='ignore')
            corr = num_df.corr(method='spearman')['target_bin'].drop('target_bin', errors='ignore').sort_values()
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')
            colors = ['#2f667a' if v >= 0 else '#94a3b8' for v in corr.values]
            ax.barh(corr.index, corr.values, color=colors)
            ax.axvline(0, color='#475569', linewidth=0.8)
            ax.set_xlabel("Koefisien Korelasi Spearman")
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Korelasi positif tertinggi: `ca`, `oldpeak`. Korelasi negatif tertinggi: `thalach`.")

# ============================================================
# TAB 3: THEORY
# ============================================================
elif active_tab == "theory":
    st.markdown("""
    <div class="content-card">
        <h3>3. Landasan Teori &amp; Metodologi</h3>
        <p>
            Penelitian ini memadukan pendekatan <em>Supervised Learning</em>, <em>Unsupervised Learning</em>,
            serta <em>Explainable AI (XAI)</em> dengan protokol anti-<em>data leakage</em> agar estimasi
            performa mencerminkan kemampuan generalisasi pada pasien baru.
        </p>
        <h4>1. Leakage-Safe Preprocessing Pipeline</h4>
        <p>
            Seluruh transformasi (imputasi <code>KNNImputer</code>, <em>encoding</em> fitur kategorikal, dan
            <em>feature scaling</em>) dibungkus di dalam <code>sklearn.pipeline.Pipeline</code> sehingga parameter
            statistik hanya dipelajari dari data latih (80%) dan diterapkan apa adanya pada data uji (20%).
        </p>
        <h4>2. Logistic Regression dengan Regularisasi L2 (Model Primer)</h4>
        <p>
            Memodelkan log-odds probabilitas penyakit jantung secara linear terhadap fitur klinis. Penalti L2 (Ridge)
            mencegah koefisien membengkak pada dataset berukuran kecil (303 baris), menghasilkan batas keputusan yang
            stabil, gap <em>overfitting</em> rendah, serta interpretabilitas klinis tinggi.
        </p>
        <h4>3. XGBoost Tuned (Model Sekunder)</h4>
        <p>
            Algoritma <em>Gradient Boosted Decision Trees</em> yang membangun pohon secara sekuensial untuk
            meminimalkan residual kesalahan. Mampu menangkap interaksi non-linear antar fitur klinis dengan
            sensitivitas (<em>recall</em>) dan skor F1 tinggi setelah <em>hyperparameter tuning</em>.
        </p>
        <h4>4. K-Means Clustering, Uji Wilcoxon, dan SHAP</h4>
        <ul>
            <li><strong>K-Means (K=3):</strong> Memetakan segmentasi risiko pasien secara tanpa supervisi untuk melihat klaster profil risiko tinggi, intermediet, dan rendah.</li>
            <li><strong>Uji Wilcoxon Signed-Rank:</strong> Uji statistik non-parametrik pada skor <em>cross-validation</em> untuk memastikan apakah perbedaan performa antar model signifikan secara statistik.</li>
            <li><strong>SHAP (SHapley Additive exPlanations):</strong> Memberikan atribusi kontribusi setiap fitur secara lokal per individu pasien pada prediksi XGBoost.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# TAB 4: MODELS
# ============================================================
elif active_tab == "models":
    st.markdown("""
    <div class="content-card">
        <h3>4. Perbandingan Model Supervised Learning</h3>
        <p>
            Evaluasi dilakukan terhadap beberapa keluarga algoritma klasifikasi menggunakan metrik
            <strong>CV F1</strong>, <strong>Test F1</strong>, <strong>Test AUC</strong>, dan
            <strong>Overfitting Gap</strong> untuk menyeimbangkan akurasi dan kemampuan generalisasi.
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("Tabel Ringkasan Eksperimen Model")
        display_df = model_results_df.copy()
        if 'Model' in display_df.columns:
            display_df = display_df.set_index('Model')
        st.dataframe(display_df, use_container_width=True)

        # Grafik perbandingan jika kolom metrik tersedia
        plot_df = model_results_df.copy()
        model_col = 'Model' if 'Model' in plot_df.columns else plot_df.columns[0]
        metric_cols = [c for c in ['Test AUC', 'Test F1', 'CV F1'] if c in plot_df.columns]
        if metric_cols:
            st.subheader("Visualisasi Perbandingan Metrik")
            fig, ax = plt.subplots(figsize=(9, 4))
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')
            x = np.arange(len(plot_df))
            width = 0.25
            palette = ['#2f667a', '#0ea5e9', '#94a3b8']
            for i, col_name in enumerate(metric_cols):
                ax.bar(x + i * width, plot_df[col_name], width=width, label=col_name, color=palette[i % len(palette)])
            ax.set_xticks(x + width * (len(metric_cols) - 1) / 2)
            ax.set_xticklabels(plot_df[model_col], rotation=15, ha='right')
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("Skor")
            ax.legend(frameon=False)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("""
        <div class="soft-info">
            <strong>Keputusan Pemilihan Model:</strong> <strong>LogReg (L2)</strong> dipilih sebagai model primer
            karena memiliki Test AUC tertinggi (0.9600) dan gap <em>overfitting</em> rendah (0.0660).
            <strong>XGBoost (Tuned)</strong> dipilih sebagai model sekunder karena meraih Test F1 tertinggi (0.9153).
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# TAB 5: PCA & CLUSTER
# ============================================================
elif active_tab == "cluster":
    st.markdown("""
    <div class="content-card">
        <h3>5. Proyeksi PCA &amp; Segmentasi K-Means (K=3)</h3>
        <p>
            Analisis tanpa supervisi dilakukan untuk memvisualisasikan sebaran pasien pada ruang 2 dimensi (PCA)
            dan mengelompokkan profil klinis menggunakan <strong>K-Means Clustering (K=3)</strong>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_p1, col_p2 = st.columns([1.25, 1])
    with col_p1:
        with st.container(border=True):
            st.subheader("Proyeksi PCA 2D Berdasarkan Status Penyakit")
            try:
                feat_df = df.drop(columns=['num', 'target_bin'], errors='ignore').apply(pd.to_numeric, errors='coerce')
                X_imp = SimpleImputer(strategy='median').fit_transform(feat_df)
                X_scaled = StandardScaler().fit_transform(X_imp)
                pca = PCA(n_components=2, random_state=42)
                pcs = pca.fit_transform(X_scaled)
                var_exp = pca.explained_variance_ratio_ * 100

                fig, ax = plt.subplots(figsize=(6.2, 4.2))
                fig.patch.set_facecolor('white')
                ax.set_facecolor('white')
                for label, name, color in [(0, 'Sehat (0)', '#2f667a'), (1, 'Penyakit Jantung (1)', '#d97706')]:
                    mask = df['target_bin'] == label
                    ax.scatter(pcs[mask, 0], pcs[mask, 1], alpha=0.75, label=name, color=color, edgecolors='white', s=45)
                ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% varians)")
                ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% varians)")
                ax.legend(frameon=False)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                st.pyplot(fig)
                plt.close(fig)
            except Exception as e:
                st.warning(f"Visualisasi PCA tidak dapat dibuat: {e}")

    with col_p2:
        with st.container(border=True):
            st.subheader("Profil Cluster Risiko (K-Means K=3)")
            cluster_data = pd.DataFrame({
                'Cluster': [0, 1, 2],
                'Proporsi Penyakit': ['88.1%', '19.2%', '32.9%'],
                'Karakteristik Utama': [
                    'Thalach rendah, Oldpeak tinggi, ca tinggi (Risiko Tinggi)',
                    'Usia muda, Thalach tinggi, ca rendah (Risiko Rendah)',
                    'Usia lanjut, faktor risiko moderat (Intermediet)'
                ]
            })
            st.table(cluster_data)
            st.caption(
                "K-Means berhasil memetakan 3 segmen risiko yang jelas. Namun, penambahan label cluster "
                "sebagai fitur tambahan tidak meningkatkan performa klasifikasi supervised secara signifikan."
            )

# ============================================================
# TAB 6: EVALUATION
# ============================================================
elif active_tab == "evaluation":
    st.markdown("""
    <div class="content-card">
        <h3>6. Evaluasi Model &amp; Analisis Error</h3>
        <p>
            Evaluasi mendalam dilakukan pada himpunan uji (<em>test set</em>) untuk meninjau rasio
            <em>False Negative</em> (pasien sakit yang terlewat) serta kontribusi global fitur melalui
            <em>Permutation Importance</em>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        with st.container(border=True):
            st.subheader("Confusion Matrix (XGBoost Tuned)")
            cm = np.array([[27, 6], [1, 27]])
            fig, ax = plt.subplots(figsize=(4.8, 3.8))
            fig.patch.set_facecolor('white')
            im = ax.imshow(cm, cmap='Blues')
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['Pred: Sehat (0)', 'Pred: Sakit (1)'])
            ax.set_yticklabels(['Aktual: Sehat (0)', 'Aktual: Sakit (1)'])
            labels_cm = [['TN = 27', 'FP = 6'], ['FN = 1', 'TP = 27']]
            for i in range(2):
                for j in range(2):
                    color = 'white' if cm[i, j] > 15 else '#0f172a'
                    ax.text(j, i, labels_cm[i][j], ha='center', va='center', color=color, fontsize=11, fontweight='bold')
            st.pyplot(fig)
            plt.close(fig)
            st.markdown("""
            <div class="soft-info">
                <strong>Recall (Sensitivitas): 96.4% (27/28).</strong> Model sangat jarang melewatkan
                pasien berisiko tinggi (hanya 1 kasus <em>False Negative</em> pada data uji).
            </div>
            """, unsafe_allow_html=True)

    with col_e2:
        with st.container(border=True):
            st.subheader("Permutation Feature Importance (XGBoost)")
            fi_df = pd.DataFrame({
                'Fitur': ['CA', 'CP', 'Thal', 'Sex'],
                'Importance': [0.046, 0.053, 0.061, 0.091]
            })
            fig, ax = plt.subplots(figsize=(5.2, 3.8))
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')
            bars = ax.barh(fi_df['Fitur'], fi_df['Importance'], color='#2f667a', height=0.55)
            ax.set_xlabel("Penurunan Skor (Permutation Importance)")
            ax.set_xlim(0, 0.115)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 0.002, bar.get_y() + bar.get_height()/2, f"{w:.3f}", va='center', fontweight='bold')
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Urutan 4 fitur paling berpengaruh: 1. Sex (0.091), 2. Thal (0.061), 3. CP (0.053), 4. CA (0.046).")

# ============================================================
# TAB 7: PREDICTION
# ============================================================
elif active_tab == "prediction":
    st.markdown("""
    <div class="content-card">
        <h3>7. Simulasi Prediksi Pasien Baru</h3>
        <p>
            Masukkan parameter klinis pasien di bawah ini. Sistem memproses data menggunakan pipeline
            <em>leakage-safe</em> dan menampilkan estimasi probabilitas dari kedua model beserta
            penjelasan lokal <strong>SHAP Waterfall</strong>.
        </p>
        <div class="disclaimer-box">
            Simulasi ini hanya untuk keperluan demonstrasi akademik dan tidak menggantikan evaluasi dokter.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Usia (tahun)", min_value=20, max_value=100, value=55)
                sex = st.selectbox("Jenis Kelamin", options=[1, 0], format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan")
                cp = st.selectbox(
                    "Tipe Nyeri Dada (cp)",
                    options=[1, 2, 3, 4],
                    format_func=lambda x: {1: "Angina Tipikal", 2: "Angina Atipikal", 3: "Nyeri Non-Angina", 4: "Asimtomatik"}[x]
                )
                trestbps = st.number_input("Tekanan Darah Istirahat (mm Hg)", min_value=80, max_value=200, value=130)
                chol = st.number_input("Kolesterol Serum (mg/dl)", min_value=100, max_value=600, value=240)

            with col2:
                fbs = st.selectbox("Gula Darah Puasa > 120 mg/dl (fbs)", options=[0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
                restecg = st.selectbox(
                    "Hasil EKG Istirahat (restecg)",
                    options=[0, 1, 2],
                    format_func=lambda x: {0: "Normal", 1: "Abnormalitas ST-T", 2: "Hipertrofi"}[x]
                )
                thalach = st.number_input("Detak Jantung Maksimum (thalach)", min_value=60, max_value=220, value=150)
                exang = st.selectbox("Angina Akibat Olahraga (exang)", options=[0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
                oldpeak = st.number_input("Depresi ST (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

            with col3:
                slope = st.selectbox(
                    "Kemiringan ST (slope)",
                    options=[1, 2, 3],
                    format_func=lambda x: {1: "Menanjak", 2: "Datar", 3: "Menurun"}[x]
                )
                ca = st.selectbox("Jumlah Pembuluh Utama (ca)", options=[0.0, 1.0, 2.0, 3.0])
                thal = st.selectbox(
                    "Defek Thalium (thal)",
                    options=[3.0, 6.0, 7.0],
                    format_func=lambda x: {3.0: "Normal", 6.0: "Defek Tetap", 7.0: "Defek Reversibel"}[x]
                )

            submit = st.form_submit_button("Lakukan Prediksi & Penjelasan", type="primary")

    if submit:
        if trestbps <= 0 or chol <= 0 or thalach <= 0:
            st.error("Input tidak valid! Nilai fisiologis tidak boleh negatif atau nol.")
        else:
            input_df = pd.DataFrame({
                'age': [age], 'sex': [sex], 'cp': [cp], 'trestbps': [trestbps],
                'chol': [chol], 'fbs': [fbs], 'restecg': [restecg], 'thalach': [thalach],
                'exang': [exang], 'oldpeak': [oldpeak], 'slope': [slope], 'ca': [ca], 'thal': [thal]
            })

            prob_logreg = logreg_model.predict_proba(input_df)[0, 1]
            prob_xgb = xgb_model.predict_proba(input_df)[0, 1]

            with st.container(border=True):
                st.subheader("Hasil Analisis Dual-Model")
                col_res1, col_res2 = st.columns(2)
                with col_res1:
                    st.metric(label="Probabilitas Risiko (Logistic Regression L2)", value=f"{prob_logreg:.1%}")
                with col_res2:
                    st.metric(label="Probabilitas Risiko (XGBoost Tuned)", value=f"{prob_xgb:.1%}")

                if prob_logreg >= 0.5 or prob_xgb >= 0.5:
                    st.warning("⚠️ **PERINGATAN RISIKO TINGGI.** Probabilitas prediksi penyakit jantung melebihi 50%. Disarankan konsultasi medis lebih lanjut.")
                else:
                    st.success("✅ **RISIKO RENDAH.** Probabilitas prediksi penyakit jantung berada di bawah 50%.")

                st.markdown("#### Penjelasan Lokal (SHAP Waterfall) — XGBoost")
                st.write("Grafik berikut menunjukkan faktor mana yang mendorong risiko naik (merah) atau turun (biru) pada pasien ini.")

                try:
                    if hasattr(xgb_model, 'named_steps'):
                        if 'prep' in xgb_model.named_steps and 'clf' in xgb_model.named_steps:
                            prep = xgb_model.named_steps['prep']
                            clf = xgb_model.named_steps['clf']
                        else:
                            prep = Pipeline(xgb_model.steps[:-1])
                            clf = xgb_model.steps[-1][1]
                        X_prep = prep.transform(input_df)
                        feat_names = prep.get_feature_names_out() if hasattr(prep, 'get_feature_names_out') else list(input_df.columns)
                    else:
                        clf = xgb_model
                        X_prep = input_df.values
                        feat_names = list(input_df.columns)

                    explainer = shap.TreeExplainer(clf)
                    shap_vals = explainer.shap_values(X_prep)
                    if isinstance(shap_vals, list):
                        shap_vals = shap_vals[1]
                    base_val = explainer.expected_value
                    if isinstance(base_val, (list, np.ndarray)):
                        base_val = base_val[1] if len(base_val) > 1 else base_val[0]

                    fig, ax = plt.subplots(figsize=(10, 4.2))
                    fig.patch.set_facecolor('white')
                    shap.waterfall_plot(
                        shap.Explanation(
                            values=shap_vals[0],
                            base_values=base_val,
                            data=X_prep[0],
                            feature_names=feat_names
                        ),
                        max_display=10,
                        show=False
                    )
                    st.pyplot(fig)
                    plt.close(fig)
                except Exception as e:
                    st.info(f"Visualisasi SHAP tidak dapat dimuat saat ini: {e}")

# ============================================================
# TAB 8: CPMK & KESIMPULAN
# ============================================================
elif active_tab == "cpmk":
    st.markdown("""
    <div class="content-card">
        <h3>8. Kesimpulan Penelitian &amp; Pemetaan CPMK</h3>
        <ol>
            <li><strong>Dua Model Terbaik:</strong> Logistic Regression L2 (AUC = 0.960) dan XGBoost Tuned (F1 = 0.915). Uji Wilcoxon (p = 0.125) membuktikan keduanya tidak berbeda signifikan secara statistik, sehingga arsitektur <em>Dual-Model</em> dipilih untuk aplikasi.</li>
            <li><strong>Interpretasi Model-Dependent:</strong> Fitur dominan (<code>ca</code>, <code>thal</code>, <code>cp</code>, <code>sex</code>) konsisten secara himpunan, namun urutan dan bobot pengaruhnya berbeda antar model sehingga penjelasan lokal SHAP sangat krusial.</li>
            <li><strong>Segmentasi Risiko:</strong> K-Means (K = 3) berhasil memetakan 3 segmen risiko (88.1%, 32.9%, 19.2% proporsi penyakit), meskipun penambahan fitur cluster tidak meningkatkan performa prediktif supervised.</li>
            <li><strong>Pencegahan Data Leakage:</strong> Protokol <em>leakage-safe</em> (fit preprocessing hanya pada data latih) wajib diterapkan sebagai standar MLOps yang baik.</li>
        </ol>
        <div class="disclaimer-box">
            <strong>Keterbatasan:</strong> Dataset berukuran kecil (303 baris) dari satu institusi (Cleveland). Validasi eksternal diperlukan sebelum model digunakan secara klinis di fasilitas kesehatan lain.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("Pemetaan Capaian Pembelajaran Mata Kuliah (CPMK — MR446)")
        cpmk_df = pd.DataFrame({
            'Kode': ['CPMK-1', 'CPMK-2', 'CPMK-3', 'CPMK-4'],
            'Capaian Pembelajaran': [
                'Mampu merumuskan masalah dan melakukan eksplorasi serta pra-pemrosesan data secara leakage-safe.',
                'Mampu membandingkan algoritma supervised dan unsupervised learning secara sistematis.',
                'Mampu melakukan evaluasi model, analisis error, uji statistik, dan interpretabilitas (XAI).',
                'Mampu membangun artefak model reproducible dan menyajikan aplikasi analitik berbasis web.'
            ],
            'Implementasi pada Proyek Heart Disease': [
                'Dataset UCI Cleveland (303×13), KNNImputer dalam Pipeline, analisis Spearman (Tab 2 & 3).',
                'Benchmark 6 algoritma supervised, hyperparameter tuning XGBoost, dan PCA + K-Means K=3 (Tab 4 & 5).',
                'Confusion Matrix (FN=1), Permutation Importance, uji Wilcoxon (p=0.125), dan SHAP Waterfall (Tab 6 & 7).',
                'Serialisasi artefak (.joblib & .json) dan deployment dashboard interaktif Streamlit (Tab 1–8).'
            ]
        })
        st.table(cpmk_df)

# ============================================================
# FOOTER
# ============================================================
st.markdown("""
<div class="app-footer">
    Hana Meisaria Retno Permataliyanti - 6320250057 · Tugas Akhir Semester MR446 · UKSW · hasil eksperimen benchmark, bukan validasi klinis
</div>
""", unsafe_allow_html=True)
