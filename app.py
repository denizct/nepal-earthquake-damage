import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# SAYFA YAPILANDIRMASI VE YOL TANIMLARI
# ==============================================================================
st.set_page_config(
    page_title="Deprem Yapı Hasar Tahmini | YBS 4015",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

# ==============================================================================
# PROJEKSİYON DOSTU DARK TEMA CSS
# ==============================================================================
st.markdown(
    """
    <style>
    html {
        scroll-behavior: smooth;
    }
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 4rem;
        max-width: 1280px;
    }

    /* Hero Kapak Kartı */
    .hero-box {
        background: linear-gradient(135deg, #111827 0%, #1E293B 60%, #172554 100%);
        border: 1px solid #334155;
        border-left: 5px solid #F97316;
        border-radius: 16px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    }
    .course-pill {
        display: inline-block;
        background: rgba(249, 115, 22, 0.16);
        color: #FB923C;
        border: 1px solid rgba(249, 115, 22, 0.45);
        border-radius: 999px;
        padding: 0.25rem 0.85rem;
        font-size: 0.84rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.9rem;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.25;
        color: #F8FAFC;
        margin: 0 0 0.7rem 0;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #CBD5E1;
        margin: 0;
    }

    /* Genel Bilgi & Ekip Kartları */
    .dark-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        height: 100%;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.30);
    }
    .dark-card-accent {
        background: #111827;
        border: 1px solid #334155;
        border-top: 3px solid #F97316;
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        height: 100%;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        text-align: center;
    }
    .kpi-val {
        font-size: 1.9rem;
        font-weight: 800;
        color: #F97316;
        line-height: 1.15;
    }
    .kpi-lbl {
        font-size: 0.85rem;
        color: #94A3B8;
        margin-top: 0.35rem;
        font-weight: 500;
    }

    /* Bölüm Başlıkları */
    .sec-anchor {
        display: block;
        position: relative;
        top: -20px;
        visibility: hidden;
    }
    .sec-header {
        margin-top: 2.4rem;
        margin-bottom: 1.1rem;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid #1E293B;
    }
    .sec-tag {
        color: #F97316;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .sec-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0.15rem 0 0 0;
    }

    /* Sidebar Hızlı Atlama Menüsü */
    .nav-link {
        display: block;
        padding: 0.55rem 0.85rem;
        margin-bottom: 0.35rem;
        border-radius: 9px;
        background: #111827;
        border: 1px solid #1E293B;
        color: #E2E8F0 !important;
        text-decoration: none !important;
        font-size: 0.9rem;
        font-weight: 500;
        transition: all 0.15s ease;
    }
    .nav-link:hover {
        background: #1E293B;
        border-color: #F97316;
        color: #FB923C !important;
    }
    .nav-link-live {
        display: block;
        padding: 0.65rem 0.9rem;
        margin-top: 0.55rem;
        border-radius: 10px;
        background: linear-gradient(90deg, #EA580C, #F97316);
        color: #FFFFFF !important;
        text-decoration: none !important;
        font-size: 0.93rem;
        font-weight: 700;
        text-align: center;
        box-shadow: 0 4px 14px rgba(249, 115, 22, 0.35);
    }
    .nav-link-live:hover {
        opacity: 0.92;
    }

    /* PNG Grafik Çerçeveleri (Beyaz Arka Plan Parlamasını Yumuşatır) */
    [data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid #334155;
        background-color: #F8FAFC;
        padding: 8px;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.48);
    }

    /* Pipeline Adım Kartları */
    .pipe-step {
        background: #111827;
        border: 1px solid #1E293B;
        border-left: 4px solid #38BDF8;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }

    /* Tahmin Sonuç Kartı */
    .pred-banner {
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid #334155;
    }
    .pred-low {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.35));
        border-left: 6px solid #10B981;
    }
    .pred-mid {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.18), rgba(120, 53, 15, 0.35));
        border-left: 6px solid #F59E0B;
    }
    .pred-high {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.22), rgba(127, 29, 29, 0.40));
        border-left: 6px solid #EF4444;
    }
    section[data-testid="stSidebar"] a.active-nav {
    background: #F97316 !important;
    border-color: #FB923C !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px rgba(249, 115, 22, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# VERİ VE MODEL YÜKLEME (ÖNBELLEKLİ)
# ==============================================================================
@st.cache_resource(show_spinner="XGBoost (Optuna Tuned) final modeli yükleniyor...")
def load_model():
    return joblib.load(ARTIFACTS_DIR / "best_model.joblib")


@st.cache_data
def load_reference_data():
    with open(ARTIFACTS_DIR / "app_reference_data.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_comparison_df():
    csv_path = ARTIFACTS_DIR / "model_comparison.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame(
        [
            {"Model": "XGBoost", "F1-Micro (Acc)": 0.7463, "F1-Micro Std": 0.0009, "F1-Macro": 0.6949, "F1-Macro Std": 0.0020, "Süre (sn)": 213.7},
            {"Model": "XGBoost (Optuna Tuned)", "F1-Micro (Acc)": 0.7462, "F1-Micro Std": 0.0011, "F1-Macro": 0.6951, "F1-Macro Std": 0.0019, "Süre (sn)": 541.2},
            {"Model": "LightGBM", "F1-Micro (Acc)": 0.7461, "F1-Micro Std": 0.0011, "F1-Macro": 0.6949, "F1-Macro Std": 0.0020, "Süre (sn)": 1424.8},
            {"Model": "Random Forest", "F1-Micro (Acc)": 0.7446, "F1-Micro Std": 0.0006, "F1-Macro": 0.6876, "F1-Macro Std": 0.0013, "Süre (sn)": 312.5},
            {"Model": "CatBoost", "F1-Micro (Acc)": 0.7445, "F1-Micro Std": 0.0012, "F1-Macro": 0.6903, "F1-Macro Std": 0.0017, "Süre (sn)": 230.6},
            {"Model": "Logistic Regression", "F1-Micro (Acc)": 0.7339, "F1-Micro Std": 0.0004, "F1-Macro": 0.6690, "F1-Macro Std": 0.0009, "Süre (sn)": 306.4},
            {"Model": "Decision Tree (max_depth=15)", "F1-Micro (Acc)": 0.7183, "F1-Micro Std": 0.0016, "F1-Macro": 0.6572, "F1-Macro Std": 0.0032, "Süre (sn)": 35.7},
            {"Model": "Logistic Regression (Balanced)", "F1-Micro (Acc)": 0.6904, "F1-Micro Std": 0.0016, "F1-Macro": 0.6627, "F1-Macro Std": 0.0014, "Süre (sn)": 197.7},
        ]
    )


@st.cache_data
def load_best_params():
    p_path = ARTIFACTS_DIR / "best_xgb_params.json"
    if p_path.exists():
        with open(p_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def show_figure(filename: str, caption: str):
    fpath = FIGURES_DIR / filename
    if fpath.exists():
        st.image(str(fpath), caption=caption, width="stretch")
    else:
        st.warning(f"Görsel bulunamadı: {fpath}")


def section_header(anchor_id: str, step_tag: str, title: str):
    st.markdown(
        f"""
        <span id="{anchor_id}" class="sec-anchor"></span>
        <div class="sec-header">
            <div class="sec-tag">{step_tag}</div>
            <div class="sec-title">{title}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_threshold(proba: np.ndarray, threshold):
    base_cls = int(np.argmax(proba))
    if threshold is not None and float(proba[2]) >= float(threshold):
        return 2, base_cls
    return base_cls, base_cls


def make_input_df(features: dict, ref: dict) -> pd.DataFrame:
    row = {}
    cat_set = set(ref["categorical_columns"])
    default_b = ref["default_building"]
    for col in ref["feature_columns"]:
        val = features.get(col, default_b[col])
        row[col] = str(val) if col in cat_set else int(val)
    return pd.DataFrame([row], columns=ref["feature_columns"])


# ==============================================================================
# SABİT ETİKET SÖZLÜKLERİ
# ==============================================================================
GRADE_META = {
    0: {"grade": 1, "name": "Düşük Hasar (Grade 1)", "short": "Düşük Hasar", "color": "#10B981", "css": "pred-low", "desc": "Yapısal bütünlük büyük ölçüde korunmuştur; küçük yüzeysel çatlaklar görülebilir."},
    1: {"grade": 2, "name": "Orta Hasar (Grade 2)", "short": "Orta Hasar", "color": "#F59E0B", "css": "pred-mid", "desc": "Belirgin yapısal hasar mevcuttur; onarım veya güçlendirme değerlendirmesi gerekir."},
    2: {"grade": 3, "name": "Ağır Hasar / Yıkım Riski (Grade 3)", "short": "Ağır Hasar", "color": "#EF4444", "css": "pred-high", "desc": "Taşıyıcı sistemde kritik hasar veya kısmi/tam yıkım riski çok yüksektir."},
}

CAT_LABELS = {
    "foundation_type": "Temel Tipi (foundation_type)",
    "ground_floor_type": "Zemin Kat Tipi (ground_floor_type)",
    "roof_type": "Çatı Tipi (roof_type)",
    "land_surface_condition": "Arazi Yüzey Koşulu (land_surface_condition)",
    "other_floor_type": "Üst Kat Döşeme Tipi (other_floor_type)",
    "position": "Bina Konumu / Bitişiklik (position)",
    "plan_configuration": "Plan Geometrisi (plan_configuration)",
    "legal_ownership_status": "Yasal Mülkiyet Durumu (legal_ownership_status)",
}

SUPERSTRUCTURE_LABELS = {
    "has_superstructure_mud_mortar_stone": "Çamur Harçlı Taş",
    "has_superstructure_cement_mortar_brick": "Çimento Harçlı Tuğla",
    "has_superstructure_rc_engineered": "Mühendislikli Betonarme (RC)",
    "has_superstructure_rc_non_engineered": "Mühendisliksiz Betonarme",
    "has_superstructure_adobe_mud": "Kerpiç / Çamur",
    "has_superstructure_stone_flag": "Yığma Taş (Harçsız)",
    "has_superstructure_cement_mortar_stone": "Çimento Harçlı Taş",
    "has_superstructure_mud_mortar_brick": "Çamur Harçlı Tuğla",
    "has_superstructure_timber": "Ahşap",
    "has_superstructure_bamboo": "Bambu",
    "has_superstructure_other": "Diğer Üst Yapı",
}

SECONDARY_USE_LABELS = {
    "has_secondary_use": "İkincil Kullanım Var",
    "has_secondary_use_agriculture": "Tarım",
    "has_secondary_use_hotel": "Otel / Konaklama",
    "has_secondary_use_rental": "Kiralık",
    "has_secondary_use_institution": "Kurum",
    "has_secondary_use_school": "Okul",
    "has_secondary_use_industry": "Sanayi / Atölye",
    "has_secondary_use_health_post": "Sağlık Ocağı",
    "has_secondary_use_gov_office": "Kamu Binası",
    "has_secondary_use_use_police": "Polis Merkezi",
    "has_secondary_use_other": "Diğer Kullanım",
}


# ==============================================================================
# KAYNAKLARI YÜKLE
# ==============================================================================
model = load_model()
ref = load_reference_data()
comp_df = load_comparison_df()
best_params = load_best_params()


# ==============================================================================
# SOL MENÜ: SABİT SUNUM KUMANDASI (HIZLI ATLAMA)
# ==============================================================================
with st.sidebar:
    st.markdown("### 🧭 Sunum Kumandası")
    st.caption("Akışı yukarıdan aşağıya takip edebilir veya tek tıkla istediğiniz bölüme atlayabilirsiniz.")

    st.markdown(
        """
        <a class="nav-link" href="#kapak">1. Kapak & Proje Künyesi</a>
        <a class="nav-link" href="#amac">2. Amaç & Problem Tanımı</a>
        <a class="nav-link" href="#eda">3. Veri Seti & Keşifsel Analiz</a>
        <a class="nav-link" href="#on-isleme">4. Ön İşleme & Sızıntısız Pipeline</a>
        <a class="nav-link" href="#modeller">5. Model Yarışı & Optuna</a>
        <a class="nav-link" href="#sonuclar">6. Test, SHAP & Saha Senaryoları</a>
        <a class="nav-link" href="#canli-tahmin">⚡ 7. Canlı Tahmin & Simülatör</a>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("**📌 Final Model Özeti**")
    st.markdown(
        """
        <div class="dark-card" style="padding: 0.9rem 1rem; font-size: 0.86rem;">
            <div><strong>Model:</strong> XGBoost (Optuna Tuned)</div>
            <div><strong>%20 Test F1-Micro:</strong> <span style="color:#F97316;font-weight:700;">0.7519</span></div>
            <div><strong>%20 Test F1-Macro:</strong> <span style="color:#38BDF8;font-weight:700;">0.7033</span></div>
            <div><strong>%40 Eşiği F1-Macro:</strong> <span style="color:#10B981;font-weight:700;">0.7051</span></div>
            <div style="margin-top:0.45rem;color:#94A3B8;">DrivenData: #320–#324 / 2.872 (İlk %11)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# BÖLÜM 1: KAPAK & PROJE KÜNYESİ
# ==============================================================================
st.markdown('<span id="kapak" class="sec-anchor"></span>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="hero-box">
        <div class="course-pill">YBS 4015 YAPAY ZEKA &nbsp;•&nbsp; DOÇ. DR. KUTAN KORUYAN</div>
        <div class="hero-title">Deprem Yapı Hasar Derecesi Tahmini ve Web Tabanlı Tahminleme Uygulaması</div>
        <p class="hero-sub">
            2015 Nepal (Gorkha) Depremi verileri üzerinde sıfır veri sızıntılı makine öğrenmesi hattı,
            SHAP açıklanabilirlik analizi, afet odaklı karar eşiği optimizasyonu ve canlı tahmin arayüzü.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Ekip Kartları
t1, t2, t3 = st.columns(3)
team_members = [
    ("2022469171", "Deniz Can Tokpunar"),
    ("2023469101", "Teo Can Kocagül"),
    ("2023469161", "Yağmur Güloğlu"),
]
for col, (stu_no, stu_name) in zip([t1, t2, t3], team_members):
    with col:
        st.markdown(
            f"""
            <div class="dark-card" style="padding: 0.9rem 1.15rem; margin-bottom: 1rem;">
                <div style="color:#94A3B8; font-size:0.8rem; font-weight:600;">ÖĞRENCİ NO: {stu_no}</div>
                <div style="color:#F8FAFC; font-size:1.08rem; font-weight:700; margin-top:0.2rem;">{stu_name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# 4 Büyük KPI Kartı
k1, k2, k3, k4 = st.columns(4)
kpis = [
    ("260.601", "Gerçek Bina Kaydı"),
    ("38", "Orijinal Özellik (Sıfır Türetme)"),
    ("0.7519", "Nihai %20 Test F1-Micro"),
    ("İlk %11", "DrivenData (#320–#324 / 2.872)"),
]
for col, (val, lbl) in zip([k1, k2, k3, k4], kpis):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-val">{val}</div>
                <div class="kpi-lbl">{lbl}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# BÖLÜM 2: AMAÇ & PROBLEM TANIMI
# ==============================================================================
section_header("amac", "BÖLÜM 02", "Amaç & Problem Tanımı")

a1, a2, a3 = st.columns(3)
with a1:
    st.markdown(
        """
        <div class="dark-card-accent">
            <h4 style="margin-top:0; color:#F8FAFC;">🌍 Gerçek Dünya Bağlamı</h4>
            <p style="color:#CBD5E1; font-size:0.94rem; line-height:1.6;">
                2015 Nepal Gorkha Depremi sonrası toplanan <strong>Richter's Predictor (DrivenData)</strong> veri seti,
                tarihteki en kapsamlı yapısal hasar envanterlerinden biridir. Amacımız; bir binanın konum, yaş,
                geometri ve taşıyıcı malzeme özelliklerinden deprem hasar derecesini öngörmektir.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with a2:
    st.markdown(
        """
        <div class="dark-card-accent">
            <h4 style="margin-top:0; color:#F8FAFC;">🎯 3 Sınıflı Sıralı Hedef</h4>
            <p style="color:#CBD5E1; font-size:0.94rem; line-height:1.6;">
                Hedef değişken (<code>damage_grade</code>) üç sıralı hasar düzeyinden oluşur:
                <strong>1 — Düşük Hasar (%9,6)</strong>, <strong>2 — Orta Hasar (%56,9)</strong> ve
                <strong>3 — Ağır Hasar (%33,5)</strong>. Belirgin sınıf dengesizliği nedeniyle tek başına
                <em>Accuracy</em> yerine <strong>F1-Micro</strong> ve <strong>F1-Macro</strong> birlikte izlenmiştir.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with a3:
    st.markdown(
        """
        <div class="dark-card-accent">
            <h4 style="margin-top:0; color:#F8FAFC;">🛡️ Afet Yönetimi ve Can Güvenliği</h4>
            <p style="color:#CBD5E1; font-size:0.94rem; line-height:1.6;">
                Deprem senaryosunda tüm hatalar eşit maliyetli değildir: <em>Ağır hasarlı bir binayı kaçırmak</em>
                (False Negative) doğrudan can kaybı riski taşır. Bu nedenle model çıktıları sadece tek bir etiketle
                değil, <strong>ayarlanabilir saha karar eşikleriyle</strong> desteklenmiştir.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# BÖLÜM 3: VERİ SETİ & KEŞİFSEL VERİ ANALİZİ (EDA)
# ==============================================================================
section_header("eda", "BÖLÜM 03", "Veri Seti Anatomisi & Keşifsel Veri Analizi (EDA)")

e1, e2, e3, e4 = st.columns(4)
anat = [
    ("3 Coğrafi ID", "geo_level_1 (31), geo_level_2 (1.414), geo_level_3 (11.595) anonim konum kodları"),
    ("5 Sayısal Özellik", "Kat sayısı, bina yaşı, alan yüzdesi, yükseklik yüzdesi, aile sayısı"),
    ("8 Kategorik Özellik", "Temel, çatı, zemin, üst kat, arazi eğimi, bitişiklik, plan ve mülkiyet"),
    ("22 İkili (Binary) Özellik", "11 üst yapı malzemesi bayrağı + 11 ikincil bina kullanım bayrağı"),
]
for col, (head, desc) in zip([e1, e2, e3, e4], anat):
    with col:
        st.markdown(
            f"""
            <div class="dark-card" style="padding: 0.95rem 1.1rem; margin-bottom: 1rem;">
                <div style="color:#38BDF8; font-weight:700; font-size:0.95rem;">{head}</div>
                <div style="color:#CBD5E1; font-size:0.84rem; margin-top:0.35rem; line-height:1.45;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

eda_tab1, eda_tab2, eda_tab3, eda_tab4, eda_tab5 = st.tabs(
    [
        "📊 1. Hedef Dağılımı",
        "📦 2. Sayısal & Age=995 Anomalisi",
        "🧱 3. Malzeme — Hasar Kırılımı",
        "🗺️ 4. Coğrafi Risk Dağılımı",
        "🔗 5. Korelasyon Matrisi",
    ]
)

with eda_tab1:
    c_img, c_txt = st.columns([2.2, 1])
    with c_img:
        show_figure("01_hedef_dagilimi.png", "Şekil 1: 260.601 Binanın Hasar Derecesi Dağılımı")
    with c_txt:
        st.markdown(
            """
            <div class="dark-card">
                <h4 style="margin-top:0; color:#FB923C;">Temel Bulgular</h4>
                <ul style="color:#CBD5E1; line-height:1.7; padding-left:1.1rem;">
                    <li><strong>Orta Hasar (%56,9)</strong> açık ara baskın sınıftır; Düşük Hasar yalnızca <strong>%9,6</strong> paya sahiptir.</li>
                    <li>Bu dengesizlik yüzünden standart modeller doğal olarak Orta Hasar'a eğilim gösterir.</li>
                    <li>Eğitim/test ayrımında ve çapraz doğrulamada mutlaka <strong>Stratified (Tabakalı)</strong> örnekleme kullanılmıştır.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

with eda_tab2:
    c_img, c_txt = st.columns([2.2, 1])
    with c_img:
        show_figure("02_sayisal_boxplot.png", "Şekil 2: Sayısal Değişkenlerin Kutu Grafikleri ve Aykırı Değerler")
    with c_txt:
        st.markdown(
            """
            <div class="dark-card">
                <h4 style="margin-top:0; color:#FB923C;">Kritik Veri Kalitesi Tespiti</h4>
                <ul style="color:#CBD5E1; line-height:1.7; padding-left:1.1rem;">
                    <li>Veri setinde eksik (<code>NaN</code>) hücre görünmese de <strong>1.390 binada <code>age == 995</code></strong> kodlanmış aykırı/bilinmeyen yaş tespit edildi.</li>
                    <li>Bunun dışında 12.319 adet birebir özdeş bina profilinin farklı hasar etiketleri taşıması, gerçek dünyadaki <em>Bayes hata sınırını</em> açıklar.</li>
                    <li><code>age == 995</code> değerleri sızıntısız pipeline içinde <code>NaN</code> yapılıp kat içi medyanla doldurulmuştur.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

with eda_tab3:
    c_img, c_txt = st.columns([2.2, 1])
    with c_img:
        show_figure("03_malzeme_hasar.png", "Şekil 3: Üst Yapı Malzemelerine Göre Hasar Derecesi Oranları")
    with c_txt:
        st.markdown(
            """
            <div class="dark-card">
                <h4 style="margin-top:0; color:#FB923C;">Yapısal Kırılganlık</h4>
                <ul style="color:#CBD5E1; line-height:1.7; padding-left:1.1rem;">
                    <li><strong>Çamur harçlı taş (<code>mud_mortar_stone</code>)</strong> ve yığma taş yapılarda ağır hasar oranı dramatik biçimde yüksektir.</li>
                    <li><strong>Mühendislikli betonarme (<code>rc_engineered</code>)</strong> ve çimento harçlı tuğla yapılarda ağır hasar en düşük seviyededir.</li>
                    <li>Bu bulgu daha sonra 4. gün SHAP açıklanabilirlik analizinde de birebir doğrulanmıştır.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

with eda_tab4:
    c_img, c_txt = st.columns([2.2, 1])
    with c_img:
        show_figure("04_bolge_hasar.png", "Şekil 4: Ana Coğrafi Bölgelere (geo_level_1_id) Göre Ağır Hasar Oranları")
    with c_txt:
        st.markdown(
            """
            <div class="dark-card">
                <h4 style="margin-top:0; color:#FB923C;">Konum = En Güçlü Sinyal</h4>
                <ul style="color:#CBD5E1; line-height:1.7; padding-left:1.1rem;">
                    <li>Fay hattına yakınlık ve zemin farkı nedeniyle bölgeler arasında <strong>%5'ten %80'in üzerine</strong> çıkan devasa hasar farkları vardır.</li>
                    <li>Konum kodları sayısal ID olduğu için doğrusal bir büyüklük ifade etmez; bu nedenle <strong>TargetEncoder</strong> ile işlenmiştir.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

with eda_tab5:
    c_img, c_txt = st.columns([2.2, 1])
    with c_img:
        show_figure("05_korelasyon_matrisi.png", "Şekil 5: Sayısal Değişkenler ve Hedef Arasındaki Pearson Korelasyon Matrisi")
    with c_txt:
        st.markdown(
            """
            <div class="dark-card">
                <h4 style="margin-top:0; color:#FB923C;">Doğrusal Olmayan İlişkiler</h4>
                <ul style="color:#CBD5E1; line-height:1.7; padding-left:1.1rem;">
                    <li>Kat sayısı ile yükseklik yüzdesi arasında beklenen yüksek pozitif korelasyon gözlenir.</li>
                    <li>Sayısal sütunların hedefle tekil doğrusal korelasyonları düşük olduğundan, <strong>ağaç topluluklarının (XGBoost/LightGBM)</strong> doğrusal modellere üstün gelmesi doğaldır.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# BÖLÜM 4: VERİ ÖN İŞLEME & SIZINTISIZ PIPELINE
# ==============================================================================
section_header("on-isleme", "BÖLÜM 04", "Veri Ön İşleme & Sıfır Veri Sızıntılı (Leakage-Free) Pipeline")

p1, p2 = st.columns(2)
with p1:
    st.markdown(
        """
        <div class="pipe-step">
            <strong style="color:#38BDF8;">1. Kilitli Kasa Ayrımı (%80 Eğitim / %20 Nihai Test)</strong><br>
            <span style="color:#CBD5E1; font-size:0.9rem;">
                260.601 bina en başta tabakalı olarak <strong>208.480 Eğitim</strong> ve <strong>52.121 Nihai Test</strong>
                setine ayrıldı. Test seti tüm model yarışı ve Optuna boyunca kilitli tutuldu; yalnızca finalde bir kez açıldı.
            </span>
        </div>
        <div class="pipe-step">
            <strong style="color:#38BDF8;">2. Anomali Temizliği & Ölçekleme</strong><br>
            <span style="color:#CBD5E1; font-size:0.9rem;">
                <code>age == 995</code> değerleri <code>NaN</code>'a çevrilip her katın yalnızca kendi eğitim verisinden
                hesaplanan <strong>medyan</strong> ile dolduruldu; sayısal sütunlar <code>StandardScaler</code> ile ölçeklendi.
            </span>
        </div>
        <div class="pipe-step">
            <strong style="color:#38BDF8;">3. Orijinal 38 Sütun Disiplini</strong><br>
            <span style="color:#CBD5E1; font-size:0.9rem;">
                Yapay domain özelliği türetilmeden orijinal 38 sütun korundu; tüm önişleme adımları tek bir
                <code>scikit-learn Pipeline</code> içine gömülerek üretim (Streamlit) ile eğitim birebir eşitlendi.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with p2:
    st.markdown(
        """
        <div class="pipe-step" style="border-left-color:#F97316;">
            <strong style="color:#FB923C;">4. Yüksek Kardinaliteli Konum Kodlaması (TargetEncoder)</strong><br>
            <span style="color:#CBD5E1; font-size:0.9rem;">
                <code>geo_level_1/2/3</code> toplamda 13.000+ benzersiz ID içerir. One-Hot patlaması yaratmadan
                her mahallenin 3 sınıf olasılık profilini <strong>sızıntısız çapraz doğrulamalı TargetEncoder</strong>
                ile 9 yoğun özelliğe dönüştürdük.
            </span>
        </div>
        <div class="pipe-step" style="border-left-color:#F97316;">
            <strong style="color:#FB923C;">5. Kategorik Kodlama (OneHotEncoder)</strong><br>
            <span style="color:#CBD5E1; font-size:0.9rem;">
                8 düşük kardinaliteli yapısal kategorik özellik (temel, çatı, zemin vb.) <code>OneHotEncoder(handle_unknown='ignore')</code>
                ile kodlandı; toplam işlem boyutu <strong>74 özelliğe</strong> ulaştı.
            </span>
        </div>
        <div class="pipe-step" style="border-left-color:#10B981;">
            <strong style="color:#34D399;">6. 5-Katlı Tabakalı Çapraz Doğrulama (5-Fold Stratified CV)</strong><br>
            <span style="color:#CBD5E1; font-size:0.9rem;">
                Ön işleyici her katta sıfırdan <code>fit_transform</code> edilerek 8 farklı model tamamen adil ve
                tekrarlanabilir koşullarda (<code>random_state=42</code>) yarıştırıldı.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# BÖLÜM 5: MODEL YARIŞI & OPTUNA OPTİMİZASYONU
# ==============================================================================
section_header("modeller", "BÖLÜM 05", "8 Modelin 5-Fold CV Yarışı & Optuna Hiperparametre Optimizasyonu")

comp_sorted = comp_df.sort_values("F1-Micro (Acc)", ascending=True).copy()

fig_comp = go.Figure()
fig_comp.add_trace(
    go.Bar(
        y=comp_sorted["Model"],
        x=comp_sorted["F1-Micro (Acc)"],
        name="F1-Micro (Accuracy)",
        orientation="h",
        marker_color=[
            "#F97316" if "Optuna" in m else "#38BDF8" for m in comp_sorted["Model"]
        ],
        text=[f"{v:.4f}" for v in comp_sorted["F1-Micro (Acc)"]],
        textposition="outside",
    )
)
fig_comp.add_trace(
    go.Bar(
        y=comp_sorted["Model"],
        x=comp_sorted["F1-Macro"],
        name="F1-Macro",
        orientation="h",
        marker_color="#10B981",
        text=[f"{v:.4f}" for v in comp_sorted["F1-Macro"]],
        textposition="outside",
    )
)
fig_comp.update_layout(
    barmode="group",
    template="plotly_dark",
    paper_bgcolor="#111827",
    plot_bgcolor="#111827",
    height=460,
    margin=dict(l=20, r=65, t=45, b=25),
    title=dict(
        text="5-Fold Stratified CV Sonuçları — Tüm Modellerin Kıyaslaması (%80 Eğitim Seti)",
        font=dict(size=15, color="#F8FAFC"),
    ),
    xaxis=dict(range=[0.60, 0.785], title="Skor", gridcolor="#1E293B"),
    yaxis=dict(title=""),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig_comp, width="stretch")

m_left, m_right = st.columns([1.45, 1])
with m_left:
    st.markdown("**📋 5-Fold CV Performans Tablosu (Sıralı)**")
    st.dataframe(
        comp_df.sort_values("F1-Micro (Acc)", ascending=False).reset_index(drop=True),
        width="stretch",
        hide_index=True,
    )
with m_right:
    st.markdown("**🎯 Neden XGBoost (Optuna Tuned) Seçildi?**")
    st.markdown(
        """
        <div class="dark-card-accent">
            <ul style="color:#CBD5E1; font-size:0.9rem; line-height:1.65; padding-left:1.1rem; margin:0;">
                <li><strong>Ağaç Toplulukları Farkı:</strong> Doğrusal ve tekil ağaç baseline'ları (<code>0.6904–0.7339</code>) geride bırakılarak <code>0.746+</code> bandına çıkıldı.</li>
                <li><strong>25 Denemelik Optuna (TPE):</strong> İç doğrulamada <code>0.7482</code>'ye ulaşan konfigürasyon; <code>max_depth=10</code>, <code>n_estimators=507</code>, <code>colsample_bytree=0.61</code> ve güçlü L2 cezası (<code>reg_lambda=3.97</code>) ile ezberlemeyi engelledi.</li>
                <li><strong>En Yüksek F1-Macro Lideri:</strong> 5-Fold CV'de tüm 8 model arasında en yüksek <strong>F1-Macro (<code>0.6951 ± 0.0019</code>)</strong> skorunu aldığı için final model seçildi.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if best_params:
        with st.expander("🔍 Kazanan Optuna Hiperparametrelerini Gör (best_xgb_params.json)"):
            st.json(best_params)


# ==============================================================================
# BÖLÜM 6: NİHAİ %20 TEST, SHAP & SAHA SENARYOLARI
# ==============================================================================
section_header("sonuclar", "BÖLÜM 06", "Nihai %20 Test Sonuçları, SHAP & Tek Modelde 3 Saha Senaryosu")

# DrivenData Benchmark Vurgu Bandı
st.markdown(
    """
    <div class="dark-card" style="border-left: 5px solid #10B981; margin-bottom: 1.2rem;">
        <div style="font-size:1.05rem; font-weight:700; color:#34D399; margin-bottom:0.35rem;">
            🏆 Uluslararası Benchmark Karşılaştırması (DrivenData — Richter's Predictor)
        </div>
        <div style="color:#E2E8F0; font-size:0.94rem; line-height:1.6;">
            Kasada kilitli tutulan <strong>52.121 test binasında</strong> final modelimiz
            <strong>F1-Micro: 0.7519</strong> ve <strong>F1-Macro: 0.7033</strong> elde etti (CV'nin de üzerine çıkarak sıfır overfitting kanıtladı).
            Orijinal yarışmada <strong>2.872 katılımcı arasında #320–#324 bandına (ilk %11)</strong> karşılık gelen bu skor,
            karmaşık model harmanlarıyla elde edilen <strong>dünya 1.'liği (0.7565)</strong> ile yalnızca <strong>0.0046</strong> farka sahiptir.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

res_tab1, res_tab2, res_tab3 = st.tabs(
    [
        "🎯 1. Karmaşıklık Matrisi (%20 Test)",
        "🧠 2. SHAP Açıklanabilirlik",
        "🚨 3. Tek Model, 3 Saha Senaryosu (Eşik Analizi)",
    ]
)

with res_tab1:
    show_figure(
        "06_confusion_matrix.png",
        "Şekil 6: Final XGBoost (Optuna Tuned) — %20 Nihai Test Seti Karmaşıklık Matrisi (52.121 Bina)",
    )
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(
            """
            <div class="dark-card">
                <div style="color:#10B981; font-weight:700;">Düşük Hasar (5.025 bina)</div>
                <div style="color:#CBD5E1; font-size:0.88rem; margin-top:0.3rem;">
                    Precision: <strong>%69,36</strong> | Recall: <strong>%54,73</strong> | F1: <strong>0.6118</strong><br>
                    Ağır hasar sanılan yalnızca <strong>70 bina (%1,39)</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            """
            <div class="dark-card">
                <div style="color:#F59E0B; font-weight:700;">Orta Hasar (29.652 bina)</div>
                <div style="color:#CBD5E1; font-size:0.88rem; margin-top:0.3rem;">
                    Precision: <strong>%75,18</strong> | Recall: <strong>%85,05</strong> | F1: <strong>0.7981</strong><br>
                    Baskın sınıf yüksek tutarlılıkla yakalanmaktadır.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r3:
        st.markdown(
            """
            <div class="dark-card">
                <div style="color:#EF4444; font-weight:700;">Ağır Hasar (17.444 bina)</div>
                <div style="color:#CBD5E1; font-size:0.88rem; margin-top:0.3rem;">
                    Precision: <strong>%76,80</strong> | Recall: <strong>%64,33</strong> | F1: <strong>0.7001</strong><br>
                    Düşük sanılan en kritik hata sadece <strong>102 bina (%0,58)</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with res_tab2:
    s1, s2 = st.columns(2)
    with s1:
        show_figure("07_shap_global_importance.png", "Şekil 7: SHAP Global Özellik Önemi (İlk 15 Özellik)")
    with s2:
        show_figure("08_shap_agir_hasar_beeswarm.png", "Şekil 8: Ağır Hasar (Grade 3) Olasılığını Sürükleyen Özellikler")
    st.markdown(
        """
        <div class="dark-card" style="margin-top:0.5rem;">
            <strong style="color:#FB923C;">SHAP Yorumu:</strong>
            <span style="color:#CBD5E1; font-size:0.92rem;">
                Model kararlarını en çok <strong>mikro konum riski (<code>geo_level_3/2</code>)</strong> ve <strong>bina yaşı (<code>age</code>)</strong>
                belirliyor. Aynı mahallede bulunan iki binanın kaderini ise <strong>çamur harçlı taş üst yapı</strong> ve
                <strong><code>foundation_type_r</code></strong> (riski artırır) ile <strong><code>ground_floor_type_v</code></strong>,
                <strong>çimento harçlı tuğla</strong> ve <strong><code>roof_type_x</code></strong> (güçlü koruma kalkanı) ayırıyor.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with res_tab3:
    st.markdown(
        """
        <div class="dark-card" style="border-left: 5px solid #F97316; margin-bottom: 1rem;">
            <strong style="color:#FB923C; font-size:1.02rem;">Tek Bir Model, Üç Farklı Saha Senaryosu:</strong>
            <span style="color:#E2E8F0; font-size:0.93rem;">
                Modeli yeniden eğitmeden yalnızca <strong>Ağır Hasar karar eşiğini</strong> ayarlayarak; genel doğruluk için
                <strong>Standart Mod (0.7519 F1-Micro)</strong>, dengeli risk tespiti için <strong>%40 Eşiği (0.7051 F1-Macro zirvesi, +1.363 ek ağır hasar tespiti)</strong>
                ve can güvenliği öncelikli tarama için <strong>%35 Eşiği (%76,19 Ağır Hasar Recall)</strong> arasında geçiş yapılabilmektedir.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    show_figure("09_threshold_tuning_cm.png", "Şekil 9: Karar Eşiğine Göre Karmaşıklık Matrislerinin Karşılaştırması")

    th_table = pd.DataFrame(
        [
            {"Saha Modu / Ağır Eşiği": "Standart (Argmax)", "F1-Micro": 0.7519, "F1-Macro": 0.7033, "Ağır Recall (%)": 64.33, "Ağır Precision (%)": 76.80, "Ağır→Orta Kaçan": 6121, "Orta→Ağır Alarm": 3320},
            {"Saha Modu / Ağır Eşiği": "Eşik >= %45", "F1-Micro": 0.7509, "F1-Macro": 0.7051, "Ağır Recall (%)": 68.06, "Ağır Precision (%)": 74.33, "Ağır→Orta Kaçan": 5470, "Orta→Ağır Alarm": 4023},
            {"Saha Modu / Ağır Eşiği": "⭐ Dengeli Risk (>= %40)", "F1-Micro": 0.7477, "F1-Macro": 0.7051, "Ağır Recall (%)": 72.14, "Ağır Precision (%)": 71.58, "Ağır→Orta Kaçan": 4758, "Orta→Ağır Alarm": 4901},
            {"Saha Modu / Ağır Eşiği": "🛡️ Yüksek Güvenlik (>= %35)", "F1-Micro": 0.7412, "F1-Macro": 0.7022, "Ağır Recall (%)": 76.19, "Ağır Precision (%)": 68.64, "Ağır→Orta Kaçan": 4052, "Orta→Ağır Alarm": 5947},
            {"Saha Modu / Ağır Eşiği": "Agresif (>= %30)", "F1-Micro": 0.7276, "F1-Macro": 0.6940, "Ağır Recall (%)": 80.35, "Ağır Precision (%)": 65.00, "Ağır→Orta Kaçan": 3327, "Orta→Ağır Alarm": 7375},
        ]
    )
    st.dataframe(th_table, width="stretch", hide_index=True)


# ==============================================================================
# BÖLÜM 7: CANLI TAHMİN & WHAT-IF GÜÇLENDİRME SİMÜLATÖRÜ
# ==============================================================================
section_header("canli-tahmin", "BÖLÜM 07 — CANLI DEMO", "Canlı Hasar Derecesi Tahmini & What-If Güçlendirme Simülatörü")

# Oturum Durumu Başlatma
if "building" not in st.session_state:
    st.session_state.building = ref["presets"]["standart_konut"]["features"].copy()
if "form_ver" not in st.session_state:
    st.session_state.form_ver = 0
if "active_source" not in st.session_state:
    st.session_state.active_source = "Hazır Senaryo: Standart Orta Riskli Konut"
if "sample_true_grade" not in st.session_state:
    st.session_state.sample_true_grade = None
if "sample_snapshot" not in st.session_state:
    st.session_state.sample_snapshot = None
if "sample_cursor" not in st.session_state:
    st.session_state.sample_cursor = 0


def load_preset(preset_key: str):
    p = ref["presets"][preset_key]
    st.session_state.building = p["features"].copy()
    st.session_state.active_source = f"Hazır Senaryo: {p['label']}"
    st.session_state.sample_true_grade = None
    st.session_state.sample_snapshot = None
    st.session_state.form_ver += 1


def draw_real_test_sample():
    samples = ref["test_samples"]
    idx = st.session_state.sample_cursor % len(samples)
    # Farklı sınıfları dengeli gezmek için (Düşük -> Orta -> Ağır -> ...)
    order = []
    n_per = len(samples) // 3
    for i in range(n_per):
        for g_off in range(3):
            pos = g_off * n_per + i
            if pos < len(samples):
                order.append(samples[pos])
    chosen = order[idx] if order else random.choice(samples)
    st.session_state.sample_cursor += 1
    st.session_state.building = chosen["features"].copy()
    st.session_state.sample_true_grade = chosen["true_grade"]
    st.session_state.sample_snapshot = chosen["features"].copy()
    st.session_state.active_source = f"%20 Test Seti Gerçek Binası (ID #{chosen['sample_id']})"
    st.session_state.form_ver += 1


# Hızlı Senaryo & Gerçek Test Binası Barı
st.markdown("**⚡ Tek Tıkla Bina Senaryosu Yükle:**")
b1, b2, b3, b4 = st.columns(4)
with b1:
    if st.button("🏚️ Riskli Kırsal Taş Ev", width="stretch"):
        load_preset("riskli_kirsal")
        st.rerun()
with b2:
    if st.button("🏠 Standart Konut", width="stretch"):
        load_preset("standart_konut")
        st.rerun()
with b3:
    if st.button("🏢 Modern Betonarme", width="stretch"):
        load_preset("modern_betonarme")
        st.rerun()
with b4:
    if st.button("🎲 Test Setinden Gerçek Bina Çek", type="primary", width="stretch"):
        draw_real_test_sample()
        st.rerun()

st.caption(f"Aktif profil kaynağı: **{st.session_state.active_source}** — Aşağıdaki herhangi bir alanı değiştirdiğinizde tahmin anlık güncellenir.")

ver = st.session_state.form_ver
b = st.session_state.building
input_vals = b.copy()

col_form, col_result = st.columns([1.18, 1.0], gap="large")

with col_form:
    # 1. COĞRAFİ KONUM (HİYERARŞİK & RİSK ETİKETLİ)
    st.markdown("#### 1. Coğrafi Konum Profili *(Eğitim Seti Risk Düzeyli)*")
    st.caption("DrivenData gizlilik gereği idari adları anonimleştirmiştir; seçimler yalnızca eğitim verisindeki gerçek hiyerarşi ve risk profillerini gösterir.")

    g1_list = ref["geo_level_1"]
    g1_lookup = {item["id"]: item for item in g1_list}
    g1_ids = [item["id"] for item in g1_list]
    cur_g1 = int(b["geo_level_1_id"])
    if cur_g1 not in g1_lookup:
        g1_lookup[cur_g1] = {"id": cur_g1, "count": 0, "heavy_pct": 0.0, "risk": "Test Bölgesi"}
        g1_ids.append(cur_g1)
    g1_idx = g1_ids.index(cur_g1)

    sel_g1 = st.selectbox(
        "Ana Bölge (geo_level_1_id)",
        options=g1_ids,
        index=g1_idx,
        format_func=lambda x: f"Bölge {x} — {g1_lookup[x]['risk']} (Ağır Hasar: %{g1_lookup[x]['heavy_pct']:.1f} | {g1_lookup[x]['count']:,} bina)",
        key=f"g1_{ver}",
    )

    g2_list = list(ref["geo_level_2_map"].get(str(sel_g1), []))
    g2_lookup = {item["id"]: item for item in g2_list}
    g2_ids = [item["id"] for item in g2_list]
    cur_g2 = int(b["geo_level_2_id"])
    if sel_g1 == cur_g1 and cur_g2 not in g2_lookup:
        g2_lookup[cur_g2] = {"id": cur_g2, "count": 0, "heavy_pct": 0.0, "risk": "Test Alt Bölgesi"}
        g2_ids.insert(0, cur_g2)
    g2_idx = g2_ids.index(cur_g2) if cur_g2 in g2_ids else 0

    sel_g2 = st.selectbox(
        "Alt Bölge / İlçe (geo_level_2_id)",
        options=g2_ids,
        index=g2_idx,
        format_func=lambda x: f"Alt Bölge {x} — {g2_lookup[x]['risk']} (Ağır: %{g2_lookup[x]['heavy_pct']:.1f} | {g2_lookup[x]['count']:,} bina)",
        key=f"g2_{ver}_{sel_g1}",
    )

    g3_list = list(ref["geo_level_3_map"].get(f"{sel_g1}_{sel_g2}", []))
    g3_lookup = {item["id"]: item for item in g3_list}
    g3_ids = [item["id"] for item in g3_list]
    cur_g3 = int(b["geo_level_3_id"])
    if (sel_g1 == cur_g1 and sel_g2 == cur_g2) and cur_g3 not in g3_lookup:
        g3_lookup[cur_g3] = {"id": cur_g3, "count": 0, "heavy_pct": 0.0, "risk": "Test Mahallesi"}
        g3_ids.insert(0, cur_g3)
    if not g3_ids:
        g3_lookup[cur_g3] = {"id": cur_g3, "count": 0, "heavy_pct": 0.0, "risk": "Test Mahallesi"}
        g3_ids = [cur_g3]
    g3_idx = g3_ids.index(cur_g3) if cur_g3 in g3_ids else 0

    sel_g3 = st.selectbox(
        "Mikro Mahalle (geo_level_3_id)",
        options=g3_ids,
        index=g3_idx,
        format_func=lambda x: f"Mahalle {x} — {g3_lookup[x]['risk']} (Ağır: %{g3_lookup[x]['heavy_pct']:.1f} | {g3_lookup[x]['count']:,} bina)",
        key=f"g3_{ver}_{sel_g1}_{sel_g2}",
    )

    input_vals["geo_level_1_id"] = int(sel_g1)
    input_vals["geo_level_2_id"] = int(sel_g2)
    input_vals["geo_level_3_id"] = int(sel_g3)

    # 2. TEMEL YAPISAL ÖLÇÜLER
    st.markdown("#### 2. Temel Yapısal Özellikler *(SHAP Yüksek Etki)*")
    n1, n2 = st.columns(2)
    with n1:
        age_max = max(200, int(b["age"]))
        input_vals["age"] = st.slider(
            "Bina Yaşı (Yıl)",
            min_value=0,
            max_value=age_max,
            value=min(int(b["age"]), age_max),
            key=f"age_{ver}",
        )
        area_max = max(100, int(b["area_percentage"]))
        input_vals["area_percentage"] = st.slider(
            "Taban Alanı Yüzdesi (Normalize)",
            min_value=1,
            max_value=area_max,
            value=max(1, min(int(b["area_percentage"]), area_max)),
            key=f"area_{ver}",
        )
    with n2:
        fl_max = max(9, int(b["count_floors_pre_eq"]))
        input_vals["count_floors_pre_eq"] = st.slider(
            "Deprem Öncesi Kat Sayısı",
            min_value=1,
            max_value=fl_max,
            value=max(1, min(int(b["count_floors_pre_eq"]), fl_max)),
            key=f"floors_{ver}",
        )
        ht_max = max(32, int(b["height_percentage"]))
        input_vals["height_percentage"] = st.slider(
            "Yükseklik Yüzdesi (Normalize)",
            min_value=2,
            max_value=ht_max,
            value=max(2, min(int(b["height_percentage"]), ht_max)),
            key=f"height_{ver}",
        )

    # 3. KRİTİK KATEGORİK VE TAŞIYICI MALZEMELER
    st.markdown("#### 3. Taşıyıcı Sistem & Kritik Yapı Elemanları")
    c1, c2, c3 = st.columns(3)
    for col_box, col_name in zip([c1, c2, c3], ["foundation_type", "ground_floor_type", "roof_type"]):
        opts = ref["categorical_options"][col_name]
        opt_lookup = {o["val"]: o for o in opts}
        opt_vals = [o["val"] for o in opts]
        cur_v = str(b[col_name])
        idx_v = opt_vals.index(cur_v) if cur_v in opt_vals else 0
        with col_box:
            input_vals[col_name] = st.selectbox(
                CAT_LABELS[col_name].split(" (")[0],
                options=opt_vals,
                index=idx_v,
                format_func=lambda v, lk=opt_lookup: f"Tip '{v}' (Ağır: %{lk[v]['heavy_pct']:.1f})",
                key=f"{col_name}_{ver}",
            )

    st.caption("Ana Üst Yapı Malzemeleri (Birden fazla seçilebilir):")
    m1, m2 = st.columns(2)
    key_materials = [
        "has_superstructure_mud_mortar_stone",
        "has_superstructure_cement_mortar_brick",
        "has_superstructure_rc_engineered",
        "has_superstructure_rc_non_engineered",
    ]
    for i, mat_col in enumerate(key_materials):
        with (m1 if i % 2 == 0 else m2):
            input_vals[mat_col] = int(
                st.checkbox(
                    SUPERSTRUCTURE_LABELS[mat_col],
                    value=bool(int(b[mat_col])),
                    key=f"{mat_col}_{ver}",
                )
            )

    # 4. KALAN 24 SÜTUN (TAM 38 SÜTUN EKSİKSİZ ERİŞİM)
    with st.expander("⚙️ Diğer Yapısal ve İkincil Kullanım Özellikleri (Kalan 24 Sütun — Tam 38 Sütun)"):
        fam_max = max(9, int(b["count_families"]))
        input_vals["count_families"] = st.number_input(
            "Binada Yaşayan Aile Sayısı (count_families)",
            min_value=0,
            max_value=fam_max,
            value=int(b["count_families"]),
            step=1,
            key=f"fam_{ver}",
        )

        st.markdown("**Diğer Kategorik Özellikler**")
        rem_cats = [
            "land_surface_condition",
            "other_floor_type",
            "position",
            "plan_configuration",
            "legal_ownership_status",
        ]
        rc_cols = st.columns(2)
        for i, col_name in enumerate(rem_cats):
            opts = ref["categorical_options"][col_name]
            opt_lookup = {o["val"]: o for o in opts}
            opt_vals = [o["val"] for o in opts]
            cur_v = str(b[col_name])
            idx_v = opt_vals.index(cur_v) if cur_v in opt_vals else 0
            with rc_cols[i % 2]:
                input_vals[col_name] = st.selectbox(
                    CAT_LABELS[col_name],
                    options=opt_vals,
                    index=idx_v,
                    format_func=lambda v, lk=opt_lookup: f"Tip '{v}' (Ağır: %{lk[v]['heavy_pct']:.1f})",
                    key=f"{col_name}_{ver}",
                )

        st.markdown("**Diğer Üst Yapı Malzemeleri**")
        rem_mats = [k for k in SUPERSTRUCTURE_LABELS if k not in key_materials]
        rm_cols = st.columns(2)
        for i, mat_col in enumerate(rem_mats):
            with rm_cols[i % 2]:
                input_vals[mat_col] = int(
                    st.checkbox(
                        SUPERSTRUCTURE_LABELS[mat_col],
                        value=bool(int(b[mat_col])),
                        key=f"{mat_col}_{ver}",
                    )
                )

        st.markdown("**İkincil Kullanım Amaçları**")
        su_cols = st.columns(2)
        for i, su_col in enumerate(SECONDARY_USE_LABELS):
            with su_cols[i % 2]:
                input_vals[su_col] = int(
                    st.checkbox(
                        SECONDARY_USE_LABELS[su_col],
                        value=bool(int(b[su_col])),
                        key=f"{su_col}_{ver}",
                    )
                )

# ==============================================================================
# SAĞ SÜTUN: ANLIK TAHMİN, SAHA EŞİĞİ & WHAT-IF SİMÜLASYONU
# ==============================================================================
with col_result:
    st.markdown("#### 🎯 Saha Karar Modu (Ağır Hasar Eşiği)")
    mode_options = {
        "Standart Mod (Argmax — En Yüksek Olasılık)": None,
        "⭐ Dengeli Risk Modu (Ağır >= %40 | 0.7051 F1-Macro)": 0.40,
        "🛡️ Yüksek Güvenlik / Afet Modu (Ağır >= %35 | %76.2 Recall)": 0.35,
    }
    selected_mode = st.radio(
        "Karar Hassasiyeti Seçin:",
        options=list(mode_options.keys()),
        index=1,
        label_visibility="collapsed",
    )
    active_threshold = mode_options[selected_mode]

    # Tahmin Çalıştır
    input_df = make_input_df(input_vals, ref)
    proba = model.predict_proba(input_df)[0]
    pred_cls, base_cls = apply_threshold(proba, active_threshold)
    meta = GRADE_META[pred_cls]

    # Ana Sonuç Kartı
    st.markdown(
        f"""
        <div class="pred-banner {meta['css']}">
            <div style="font-size:0.82rem; font-weight:700; letter-spacing:0.06em; color:#E2E8F0; text-transform:uppercase;">
                Model Tahmini
            </div>
            <div style="font-size:1.7rem; font-weight:800; color:{meta['color']}; margin:0.2rem 0 0.4rem 0;">
                {meta['name']}
            </div>
            <div style="color:#E2E8F0; font-size:0.9rem; line-height:1.5;">
                {meta['desc']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred_cls != base_cls:
        st.warning(
            f"**Karar Eşiği Müdahalesi Devrede:** Standart (Argmax) modunda tahmin "
            f"**{GRADE_META[base_cls]['short']}** iken, Ağır Hasar olasılığı (**%{proba[2]*100:.1f}**) "
            f"seçili eşiği (**%{int(active_threshold*100)}**) aştığı için sistem can güvenliği uyarısı verdi."
        )

    # Eğer test setinden gerçek bina çekildiyse ve kullanıcı değiştirmediyse gerçek etiketi kıyasla
    if st.session_state.sample_true_grade is not None and st.session_state.sample_snapshot is not None:
        is_unmodified = all(
            str(input_vals[c]) == str(st.session_state.sample_snapshot[c])
            for c in ref["feature_columns"]
        )
        if is_unmodified:
            true_cls = st.session_state.sample_true_grade - 1
            true_name = GRADE_META[true_cls]["name"]
            if pred_cls == true_cls:
                st.success(f"✅ **Gerçek Deprem Sonucuyla Birebir Örtüştü!** (Gerçek Etiket: **{true_name}**)")
            else:
                st.info(f"ℹ️ **Gerçek Deprem Etiketi:** {true_name} *(Model tahmini: {meta['name']})*")
        else:
            st.caption("✏️ *Test binası üzerinde değişiklik yaptınız; şu an özel kullanıcı senaryosu hesaplanıyor.*")

    # 3 Sınıf Olasılık Bar Grafiği (Plotly Dark)
    labels_p = ["Düşük Hasar (1)", "Orta Hasar (2)", "Ağır Hasar (3)"]
    colors_p = ["#10B981", "#F59E0B", "#EF4444"]
    fig_prob = go.Figure(
        go.Bar(
            x=[float(p * 100) for p in proba],
            y=labels_p,
            orientation="h",
            marker_color=colors_p,
            text=[f"%{p*100:.1f}" for p in proba],
            textposition="outside",
            textfont=dict(size=13, color="#F8FAFC"),
        )
    )
    if active_threshold is not None:
        fig_prob.add_vline(
            x=active_threshold * 100,
            line_width=2,
            line_dash="dash",
            line_color="#F97316",
            annotation_text=f"Ağır Eşiği (%{int(active_threshold*100)})",
            annotation_position="top right",
            annotation_font_color="#FB923C",
        )
    fig_prob.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        height=245,
        margin=dict(l=10, r=55, t=35, b=20),
        title=dict(text="Sınıf Bazlı Hasar Olasılıkları (%)", font=dict(size=14, color="#F8FAFC")),
        xaxis=dict(range=[0, 108], title="Olasılık (%)", gridcolor="#1E293B"),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_prob, width="stretch")

    # 3 Küçük Metrik
    pm1, pm2, pm3 = st.columns(3)
    pm1.metric("Düşük Hasar", f"%{proba[0]*100:.1f}")
    pm2.metric("Orta Hasar", f"%{proba[1]*100:.1f}")
    pm3.metric("Ağır Hasar", f"%{proba[2]*100:.1f}")

    # WHAT-IF GÜÇLENDİRME SİMÜLATÖRÜ
    st.markdown("---")
    st.markdown("#### 🔬 What-If Yapısal Simülatör *(Aynı Mahallede Yapıyı Değiştir)*")
    sim_choice = st.radio(
        "Simülasyon senaryosu:",
        options=[
            "🏗️ Betonarme Güçlendirme (RC + Çimento Tuğla + Zemin 'v' + Çatı 'x')",
            "🏚️ Geleneksel Kırsal Yapıya Çevir (Çamur Taş + Temel 'r' + Yaş >= 35)",
        ],
        label_visibility="collapsed",
    )

    sim_vals = input_vals.copy()
    if sim_choice.startswith("🏗️"):
        sim_vals["age"] = min(int(sim_vals["age"]), 5)
        sim_vals["foundation_type"] = "i"
        sim_vals["ground_floor_type"] = "v"
        sim_vals["roof_type"] = "x"
        for weak in [
            "has_superstructure_mud_mortar_stone",
            "has_superstructure_adobe_mud",
            "has_superstructure_stone_flag",
            "has_superstructure_mud_mortar_brick",
        ]:
            sim_vals[weak] = 0
        sim_vals["has_superstructure_rc_engineered"] = 1
        sim_vals["has_superstructure_cement_mortar_brick"] = 1
        sim_label = "Güçlendirilmiş Yapı"
    else:
        sim_vals["age"] = max(int(sim_vals["age"]), 35)
        sim_vals["foundation_type"] = "r"
        sim_vals["ground_floor_type"] = "f"
        sim_vals["roof_type"] = "n"
        for strong in [
            "has_superstructure_rc_engineered",
            "has_superstructure_rc_non_engineered",
            "has_superstructure_cement_mortar_brick",
        ]:
            sim_vals[strong] = 0
        sim_vals["has_superstructure_mud_mortar_stone"] = 1
        sim_label = "Geleneksel Kırsal Yapı"

    sim_df = make_input_df(sim_vals, ref)
    sim_proba = model.predict_proba(sim_df)[0]
    delta_heavy = (sim_proba[2] - proba[2]) * 100
    delta_low = (sim_proba[0] - proba[0]) * 100

    sc1, sc2 = st.columns(2)
    sc1.metric(
        "Simülasyon Ağır Hasar Riski",
        f"%{sim_proba[2]*100:.1f}",
        delta=f"{delta_heavy:+.1f} puan",
        delta_color="inverse",
    )
    sc2.metric(
        "Simülasyon Düşük Hasar Olasılığı",
        f"%{sim_proba[0]*100:.1f}",
        delta=f"{delta_low:+.1f} puan",
    )

    fig_sim = go.Figure()
    fig_sim.add_trace(
        go.Bar(
            name="Mevcut Bina",
            x=labels_p,
            y=[float(p * 100) for p in proba],
            marker_color="#64748B",
            text=[f"%{p*100:.1f}" for p in proba],
            textposition="outside",
        )
    )
    fig_sim.add_trace(
        go.Bar(
            name=sim_label,
            x=labels_p,
            y=[float(p * 100) for p in sim_proba],
            marker_color="#F97316",
            text=[f"%{p*100:.1f}" for p in sim_proba],
            textposition="outside",
        )
    )
    fig_sim.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        height=260,
        margin=dict(l=15, r=15, t=35, b=20),
        yaxis=dict(range=[0, 112], title="Olasılık (%)", gridcolor="#1E293B"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_sim, width="stretch")


# ==============================================================================
# ALT BİLGİ
# ==============================================================================
st.markdown("---")
st.caption(
    "YBS 4015 Yapay Zeka • Doç. Dr. Kutan Koruyan • Deniz Can Tokpunar, Teo Can Kocagül, Yağmur Güloğlu • "
    "Veri Kaynağı: DrivenData — Richter's Predictor (2015 Nepal Depremi)"
)
import streamlit.components.v1 as components

components.html(
    """
<script>
(function() {
    const parentWin = window.parent;
    const parentDoc = parentWin.document;

    if (parentWin.__scrollSpyCleanup) {
        parentWin.__scrollSpyCleanup();
    }

    function getPairs() {
        const links = Array.from(
            parentDoc.querySelectorAll('section[data-testid="stSidebar"] a[href^="#"]')
        );
        return links
            .map(link => {
                const id = link.getAttribute('href').slice(1);
                const el = parentDoc.getElementById(id);
                return el ? { link, el } : null;
            })
            .filter(Boolean);
    }

    function setActive(activeLink, pairs) {
        pairs.forEach(({ link }) => link.classList.remove('active-nav'));
        if (activeLink) activeLink.classList.add('active-nav');
    }

    function findScrollContainer() {
        const candidates = [
            parentDoc.querySelector('[data-testid="stAppViewContainer"]'),
            parentDoc.querySelector('[data-testid="stMain"]'),
            parentDoc.querySelector('section.main'),
            parentDoc.documentElement,
        ].filter(Boolean);

        for (const c of candidates) {
            if (c.scrollHeight > c.clientHeight + 20) return c;
        }
        return parentDoc.documentElement;
    }

    function updateActive() {
        const pairs = getPairs();
        if (!pairs.length) return;

        const sc = findScrollContainer();
        const nearBottom = sc.scrollHeight - sc.scrollTop - sc.clientHeight < 60;
        if (nearBottom) {
            setActive(pairs[pairs.length - 1].link, pairs);
            return;
        }

        let current = pairs[0].link;
        for (const item of pairs) {
            if (item.el.getBoundingClientRect().top <= 180) {
                current = item.link;
            }
        }
        setActive(current, pairs);
    }

    const targets = [
        parentWin,
        parentDoc,
        parentDoc.querySelector('[data-testid="stAppViewContainer"]'),
        parentDoc.querySelector('[data-testid="stMain"]'),
        parentDoc.querySelector('section.main'),
    ].filter(Boolean);

    targets.forEach(t => t.addEventListener('scroll', updateActive, { passive: true }));

    function onClick(e) {
        const link = e.target.closest('section[data-testid="stSidebar"] a[href^="#"]');
        if (!link) return;
        setActive(link, getPairs());
        setTimeout(updateActive, 400);
    }
    parentDoc.addEventListener('click', onClick);

    parentWin.__scrollSpyCleanup = function() {
        targets.forEach(t => t.removeEventListener('scroll', updateActive));
        parentDoc.removeEventListener('click', onClick);
    };

    updateActive();
    setTimeout(updateActive, 300);
})();
</script>
""",
    height=0,
)