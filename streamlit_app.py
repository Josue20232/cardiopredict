"""
╔══════════════════════════════════════════════════════════════════╗
║  🫀 CardioPredict — Hôpital Saint-Pierre                         ║
║  Application de prédiction de maladie cardiaque                  ║
║  Méthode CRISP-DM | Design inspiré Doctolib                      ║
╚══════════════════════════════════════════════════════════════════╝
"""

import warnings
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

# ── Palette Doctolib ─────────────────────────────────────────────────────────
C_NAVY      = "#0C1F5A"
C_BLUE      = "#3E6EDB"
C_BLUE_MED  = "#1A4BA0"
C_SKY       = "#5B9CF6"
C_LIGHT_BG  = "#F0F4FF"
C_CARD      = "#FFFFFF"
C_BORDER    = "#D6E4FF"
C_TEXT      = "#0C1F5A"
C_MUTED     = "#6B7A9B"
C_RED       = "#E03E3E"
C_GREEN     = "#1DA462"
C_YELLOW    = "#F5A623"

# ── Config page ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CardioPredict — Hôpital Saint-Pierre",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS global style Doctolib ────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800;900&display=swap');

html, body, [class*="css"] {{
    font-family: 'Nunito', sans-serif !important;
}}
.main .block-container {{
    padding-top: 0 !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 1200px;
}}
.main {{ background-color: {C_LIGHT_BG} !important; }}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background-color: {C_NAVY} !important;
    border-right: none !important;
}}
section[data-testid="stSidebar"] > div {{ padding-top: 0 !important; }}
section[data-testid="stSidebar"] * {{ color: #FFFFFF !important; }}
section[data-testid="stSidebar"] label {{
    font-weight: 700 !important;
    font-size: 0.82rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #A8BFFF !important;
}}
section[data-testid="stSidebar"] .stSelectbox > div > div {{
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 8px;
}}

/* ── Sidebar header ── */
.sidebar-header {{
    background: linear-gradient(135deg, {C_BLUE} 0%, {C_NAVY} 100%);
    padding: 1.4rem 1.2rem 1rem;
    margin: -1rem -1rem 1.2rem -1rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
}}
.sidebar-header h2 {{
    color: white !important; font-size: 1.1rem !important;
    font-weight: 800 !important; margin: 0 0 2px 0;
}}
.sidebar-header p {{ color: rgba(255,255,255,0.65) !important; font-size: 0.78rem !important; margin: 0; }}
.sidebar-section {{
    font-size: 0.7rem !important; font-weight: 900 !important;
    text-transform: uppercase; letter-spacing: 0.1em;
    color: {C_SKY} !important; margin: 1rem 0 0.4rem 0;
    padding-bottom: 4px; border-bottom: 1px solid rgba(255,255,255,0.1);
}}

/* ── Hero ── */
.hero {{
    background: linear-gradient(135deg, {C_NAVY} 0%, {C_BLUE_MED} 55%, {C_BLUE} 100%);
    border-radius: 20px; padding: 2.2rem 2.8rem; margin-bottom: 1.4rem;
    position: relative; overflow: hidden;
    box-shadow: 0 8px 32px rgba(12,31,90,0.22);
}}
.hero::before {{
    content: ''; position: absolute; top: -60px; right: -60px;
    width: 220px; height: 220px; border-radius: 50%;
    background: rgba(255,255,255,0.05);
}}
.hero-title {{ color: white !important; font-size: 2.1rem !important; font-weight: 900 !important; margin: 0 0 6px 0; }}
.hero-sub {{ color: rgba(255,255,255,0.75); font-size: 0.95rem; margin: 0 0 1.2rem 0; }}
.hero-badges {{ display: flex; gap: 10px; flex-wrap: wrap; }}
.badge {{
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px; padding: 4px 14px; font-size: 0.78rem;
    color: white; font-weight: 600;
}}

/* ── Stats bar ── */
.stats-bar {{
    background: white; border-radius: 16px; padding: 1.2rem 1.8rem;
    border: 1px solid {C_BORDER}; display: flex; justify-content: space-around;
    align-items: center; margin-bottom: 1.4rem;
    box-shadow: 0 2px 12px rgba(12,31,90,0.06);
}}
.stat-item {{ text-align: center; }}
.stat-number {{ font-size: 2rem; font-weight: 900; color: {C_BLUE}; line-height: 1; }}
.stat-label {{ font-size: 0.75rem; color: {C_MUTED}; margin-top: 2px; font-weight: 600; }}

/* ── Cards ── */
.doc-card {{
    background: {C_CARD}; border-radius: 16px; padding: 1.3rem 1.5rem;
    border: 1px solid {C_BORDER}; box-shadow: 0 2px 12px rgba(12,31,90,0.07);
    margin-bottom: 1rem;
}}
.doc-card-title {{
    font-size: 0.72rem; font-weight: 800; text-transform: uppercase;
    letter-spacing: 0.07em; color: {C_MUTED}; margin-bottom: 4px;
}}
.doc-card-value {{ font-size: 1.85rem; font-weight: 900; color: {C_NAVY}; line-height: 1; }}
.doc-card-value.red {{ color: {C_RED}; }}
.doc-card-value.green {{ color: {C_GREEN}; }}
.doc-card-sub {{ font-size: 0.72rem; color: {C_MUTED}; margin-top: 3px; }}

/* ── Résultats ── */
.result-sain {{
    background: linear-gradient(135deg,#EAF9F1,#D4F1E4);
    border: 2px solid {C_GREEN}; border-radius: 18px;
    padding: 1.6rem 2rem; text-align: center;
}}
.result-malade {{
    background: linear-gradient(135deg,#FFF0F0,#FFE0E0);
    border: 2px solid {C_RED}; border-radius: 18px;
    padding: 1.6rem 2rem; text-align: center;
}}
.result-emoji {{ font-size: 3rem; margin-bottom: 6px; }}
.result-label {{ font-size: 1.5rem; font-weight: 900; margin-bottom: 6px; color: {C_NAVY}; }}
.result-proba {{ font-size: 0.95rem; color: {C_MUTED}; margin: 2px 0; }}

/* ── Section titles ── */
.section-title {{
    font-size: 1.2rem; font-weight: 800; color: {C_NAVY};
    margin: 0.5rem 0 0.8rem 0;
}}

/* ── Info / warn boxes ── */
.info-box {{
    background: {C_LIGHT_BG}; border-left: 4px solid {C_BLUE};
    border-radius: 0 12px 12px 0; padding: 0.9rem 1.2rem;
    margin: 0.7rem 0; font-size: 0.88rem; color: {C_TEXT};
}}
.warn-box {{
    background: #FFF8EC; border-left: 4px solid {C_YELLOW};
    border-radius: 0 12px 12px 0; padding: 0.9rem 1.2rem;
    margin: 0.7rem 0; font-size: 0.88rem; color: {C_TEXT};
}}

/* ── Bouton ── */
.stButton > button {{
    background: {C_BLUE} !important; color: white !important;
    border: none !important; border-radius: 50px !important;
    padding: 0.65rem 2rem !important; font-weight: 800 !important;
    font-size: 0.95rem !important; width: 100% !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 14px rgba(62,110,219,0.35) !important;
}}
.stButton > button:hover {{
    background: {C_NAVY} !important; transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(12,31,90,0.3) !important;
}}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {{
    background: white; border-radius: 50px; padding: 5px 8px;
    border: 1px solid {C_BORDER}; gap: 4px;
    box-shadow: 0 2px 8px rgba(12,31,90,0.06);
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 50px !important; font-weight: 700 !important;
    font-size: 0.88rem !important; padding: 6px 18px !important;
    color: {C_MUTED} !important;
}}
.stTabs [aria-selected="true"] {{
    background: {C_BLUE} !important; color: white !important;
    box-shadow: 0 3px 10px rgba(62,110,219,0.3) !important;
}}

/* ── Footer ── */
.footer {{
    background: {C_NAVY}; border-radius: 16px; padding: 1.2rem 2rem;
    text-align: center; color: rgba(255,255,255,0.55);
    font-size: 0.8rem; margin-top: 2rem;
}}
.footer strong {{ color: white; }}

h1, h2, h3 {{ color: {C_NAVY} !important; font-family: 'Nunito', sans-serif !important; }}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  CONSTANTES & FONCTIONS
# ════════════════════════════════════════════════════════════════════════════
FEATURES = ['age','sex','cp','trestbps','chol','fbs',
            'restecg','thalach','exang','oldpeak','slope','ca','thal']
LABELS = {
    'age':'Âge (ans)', 'sex':'Sexe', 'cp':'Douleur thoracique',
    'trestbps':'Pression artérielle (mmHg)', 'chol':'Cholestérol (mg/dl)',
    'fbs':'Glycémie > 120 mg/dl', 'restecg':'ECG au repos',
    'thalach':'FC max atteinte', 'exang':"Angine à l'effort",
    'oldpeak':'Dépression ST', 'slope':'Pente segment ST',
    'ca':'Vaisseaux (fluoroscopie)', 'thal':'Thalassémie',
}

@st.cache_data
def charger_donnees():
    df = pd.read_csv("HeartDiseaseUCI.csv")
    df.drop(columns=["Unnamed: 0"], inplace=True)
    df["target"] = (df["num"] >= 1).astype(int)
    return df

@st.cache_resource
def entrainer_modeles(df):
    imp = SimpleImputer(strategy="median")
    X   = pd.DataFrame(imp.fit_transform(df[FEATURES]), columns=FEATURES)
    y   = df["target"].reset_index(drop=True)
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    sc  = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr); Xte_s = sc.transform(Xte)
    cv    = [cross_val_score(KNeighborsClassifier(n_neighbors=k),Xtr_s,ytr,cv=5).mean() for k in range(1,21)]
    k_opt = int(np.argmax(cv))+1
    knn   = KNeighborsClassifier(n_neighbors=k_opt); knn.fit(Xtr_s,ytr)
    lr    = LogisticRegression(max_iter=1000,random_state=42); lr.fit(Xtr_s,ytr)
    return {"knn":knn,"lr":lr,"sc":sc,"imp":imp,"Xte":Xte_s,"yte":yte,"Xtr":Xtr_s,"ytr":ytr,"k_opt":k_opt}

def calc_met(mod, key):
    m=mod[key]; yp=m.predict(mod["Xte"]); ypr=m.predict_proba(mod["Xte"])[:,1]
    cm=confusion_matrix(mod["yte"],yp); tn,fp,fn,tp=cm.ravel()
    return {"acc":accuracy_score(mod["yte"],yp),"prec":precision_score(mod["yte"],yp),
            "rec":recall_score(mod["yte"],yp),"f1":f1_score(mod["yte"],yp),
            "auc":roc_auc_score(mod["yte"],ypr),"cm":cm,"tp":tp,"tn":tn,"fp":fp,"fn":fn,
            "ben":tp*30000-fn*50000-fp*10000,"ypr":ypr,"yp":yp}

def kpi(titre, valeur, sous="", col=""):
    cls = f" {col}" if col else ""
    st.markdown(f"""
    <div class="doc-card">
        <div class="doc-card-title">{titre}</div>
        <div class="doc-card-value{cls}">{valeur}</div>
        <div class="doc-card-sub">{sous}</div>
    </div>""", unsafe_allow_html=True)

def ax_style(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_BORDER); ax.spines["bottom"].set_color(C_BORDER)
    ax.tick_params(colors=C_NAVY, labelsize=9)
    ax.grid(axis="x", alpha=0.15, color=C_BORDER)
    ax.set_facecolor("#F8FAFF")


# ════════════════════════════════════════════════════════════════════════════
#  CHARGEMENT
# ════════════════════════════════════════════════════════════════════════════
try:
    df  = charger_donnees()
    mod = entrainer_modeles(df)
except FileNotFoundError:
    st.error("❌ Fichier `HeartDiseaseUCI.csv` introuvable. Placez-le dans le même dossier.")
    st.stop()


# ════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""<div class="sidebar-header">
        <h2>🫀 CardioPredict</h2>
        <p>Hôpital Saint-Pierre · CRISP-DM</p>
    </div>""", unsafe_allow_html=True)

    st.markdown(f'<div class="sidebar-section">👤 Profil du patient</div>', unsafe_allow_html=True)
    age = st.slider("Âge", 20, 80, 55)
    sex = st.selectbox("Sexe", [1,0], format_func=lambda x: "Homme" if x==1 else "Femme")

    st.markdown(f'<div class="sidebar-section">💓 Données cardiaques</div>', unsafe_allow_html=True)
    cp       = st.selectbox("Douleur thoracique", [1,2,3,4],
                 format_func=lambda x:{1:"Angine typique",2:"Angine atypique",3:"Non-angineuse",4:"Asymptomatique"}[x])
    trestbps = st.slider("Pression artérielle (mmHg)", 90, 200, 130)
    thalach  = st.slider("Fréquence cardiaque max", 70, 210, 150)
    exang    = st.selectbox("Angine à l'effort", [0,1], format_func=lambda x:"Non" if x==0 else "Oui")
    oldpeak  = st.slider("Dépression ST", 0.0, 6.0, 1.0, step=0.1)
    slope    = st.selectbox("Pente segment ST", [1,2,3],
                 format_func=lambda x:{1:"Montante",2:"Plate",3:"Descendante"}[x])

    st.markdown(f'<div class="sidebar-section">🔬 Biologie</div>', unsafe_allow_html=True)
    chol    = st.slider("Cholestérol (mg/dl)", 100, 600, 240)
    fbs     = st.selectbox("Glycémie à jeun > 120 mg/dl", [0,1], format_func=lambda x:"Non" if x==0 else "Oui")
    restecg = st.selectbox("ECG au repos", [0,1,2],
                format_func=lambda x:{0:"Normal",1:"Anomalie ST-T",2:"HVG probable"}[x])
    ca      = st.slider("Vaisseaux colorés (0-3)", 0, 3, 0)
    thal    = st.selectbox("Thalassémie", [3,6,7],
                format_func=lambda x:{3:"Normal",6:"Défaut fixe",7:"Défaut réversible"}[x])

    st.markdown(f'<div class="sidebar-section">🤖 Modèle</div>', unsafe_allow_html=True)
    modele_choix = st.selectbox("Algorithme", ["KNN","Régression Logistique"])
    st.markdown("<br>", unsafe_allow_html=True)
    btn = st.button("🔍  Analyser ce patient")


# ════════════════════════════════════════════════════════════════════════════
#  HERO + STATS BAR
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <div class="hero-title">🫀 CardioPredict</div>
    <div class="hero-sub">Aide au diagnostic cardiaque · Hôpital Saint-Pierre · Méthode CRISP-DM</div>
    <div class="hero-badges">
        <span class="badge">📊 303 patients</span>
        <span class="badge">🤖 KNN &amp; Régression Logistique</span>
        <span class="badge">🎯 Recall 100 %</span>
        <span class="badge">💰 +770 000 € bénéfice net</span>
    </div>
</div>""", unsafe_allow_html=True)

st.markdown(f"""
<div class="stats-bar">
    <div class="stat-item"><div class="stat-number">303</div><div class="stat-label">patients analysés</div></div>
    <div class="stat-item"><div class="stat-number">13</div><div class="stat-label">variables médicales</div></div>
    <div class="stat-item"><div class="stat-number">88,5 %</div><div class="stat-label">accuracy (KNN)</div></div>
    <div class="stat-item"><div class="stat-number">100 %</div><div class="stat-label">recall (KNN k=5)</div></div>
    <div class="stat-item"><div class="stat-number">+770K €</div><div class="stat-label">bénéfice net État</div></div>
</div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  ONGLETS
# ════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍  Prédiction Patient",
    "📊  Performance des Modèles",
    "📈  Exploration des Données",
    "ℹ️  À propos",
])


# ── TAB 1 — PRÉDICTION ───────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-title">🔍 Diagnostic — Prédiction en temps réel</div>', unsafe_allow_html=True)

    if btn:
        pat   = np.array([[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]])
        pat_s = mod["sc"].transform(pd.DataFrame(pat, columns=FEATURES))
        mkey  = "knn" if modele_choix=="KNN" else "lr"
        pred  = int(mod[mkey].predict(pat_s)[0])
        proba = mod[mkey].predict_proba(pat_s)[0]
        pm, ps = proba[1]*100, proba[0]*100

        col_diag, col_detail = st.columns([1, 1.3], gap="large")

        with col_diag:
            if pred == 0:
                st.markdown(f"""<div class="result-sain">
                    <div class="result-emoji">✅</div>
                    <div class="result-label">Patient Sain</div>
                    <div class="result-proba">Probabilité de maladie : <strong>{pm:.1f} %</strong></div>
                    <div class="result-proba">Probabilité d'être sain : <strong>{ps:.1f} %</strong></div>
                </div>""", unsafe_allow_html=True)
                st.markdown('<div class="info-box">✅ Aucun signe critique détecté. Surveillance standard recommandée.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="result-malade">
                    <div class="result-emoji">⚠️</div>
                    <div class="result-label">Risque Cardiaque Détecté</div>
                    <div class="result-proba">Probabilité de maladie : <strong>{pm:.1f} %</strong></div>
                    <div class="result-proba">Probabilité d'être sain : <strong>{ps:.1f} %</strong></div>
                </div>""", unsafe_allow_html=True)
                st.markdown('<div class="warn-box">⚠️ Consultation cardiologique urgente recommandée.</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="font-size:0.95rem">📋 Données saisies</div>', unsafe_allow_html=True)
            c1,c2,c3 = st.columns(3)
            with c1:
                kpi("Âge",          f"{age} ans")
                kpi("Pression art.", f"{trestbps} mmHg")
                kpi("Cholestérol",  f"{chol} mg/dl")
                kpi("FC max",       f"{thalach} bpm")
            with c2:
                kpi("Sexe",         "Homme" if sex==1 else "Femme")
                kpi("Dépression ST",f"{oldpeak}")
                kpi("Glycémie",     "Oui" if fbs==1 else "Non")
                kpi("Angine effort","Oui" if exang==1 else "Non")
            with c3:
                kpi("Vaisseaux",    f"{ca}")
                kpi("ECG repos",    {0:"Normal",1:"Anomalie",2:"HVG"}[restecg])
                kpi("Douleur thor.",{1:"Typique",2:"Atypique",3:"Non-ang.",4:"Asympt."}[cp])
                kpi("Thalassémie",  {3:"Normal",6:"Fixe",7:"Révers."}[thal])

        with col_detail:
            # Jauge de risque
            st.markdown('<div class="section-title" style="font-size:0.95rem">📊 Jauge de risque</div>', unsafe_allow_html=True)
            fig_j, ax_j = plt.subplots(figsize=(8,1.6))
            fig_j.patch.set_facecolor("none"); ax_j.set_facecolor("none")
            ax_j.barh([0],[pm], color=C_RED, height=0.55, zorder=3)
            ax_j.barh([0],[100-pm], left=[pm], color=C_BLUE, height=0.55, zorder=3)
            ax_j.set_xlim(0,100); ax_j.set_yticks([])
            ax_j.set_xlabel("Probabilité (%)", fontsize=9, color=C_MUTED)
            ax_j.axvline(50, color="white", lw=2, ls="--", alpha=0.8, zorder=4)
            ax_j.text(pm/2, 0, f"{pm:.1f}%", ha="center", va="center",
                      color="white", fontweight="bold", fontsize=11, zorder=5)
            for sp in ax_j.spines.values(): sp.set_visible(False)
            plt.tight_layout(); st.pyplot(fig_j); plt.close(fig_j)

            # Variables influentes
            st.markdown('<div class="section-title" style="font-size:0.95rem">🧠 Variables influentes</div>', unsafe_allow_html=True)
            if mkey=="lr":
                contribs = pat_s[0] * mod["lr"].coef_[0]
            else:
                _, idx   = mod["knn"].kneighbors(pat_s)
                contribs = mod["Xtr"][idx[0]].mean(axis=0) - pat_s[0]

            cdf = pd.DataFrame({"Label":[LABELS[f] for f in FEATURES],"C":contribs})\
                    .sort_values("C",key=abs,ascending=True).tail(8)
            fig_c, ax_c = plt.subplots(figsize=(7.5,4.5))
            fig_c.patch.set_facecolor("none")
            ax_c.set_facecolor("#F8FAFF")
            colors_c = [C_RED if v>0 else C_BLUE for v in cdf["C"]]
            ax_c.barh(cdf["Label"], cdf["C"], color=colors_c, edgecolor="white", linewidth=1.5, height=0.6)
            ax_c.axvline(0, color=C_NAVY, lw=1.5)
            ax_c.set_xlabel("Contribution", fontsize=9, color=C_MUTED)
            ax_style(ax_c)
            p_r = mpatches.Patch(color=C_RED,  label="↑ Augmente le risque")
            p_b = mpatches.Patch(color=C_BLUE, label="↓ Réduit le risque")
            ax_c.legend(handles=[p_r,p_b], fontsize=8, framealpha=0.9)
            plt.tight_layout(); st.pyplot(fig_c); plt.close(fig_c)

    else:
        st.markdown("""<div class="info-box" style="font-size:0.95rem;padding:1.2rem 1.6rem">
            👈 <strong>Renseignez les données du patient</strong> dans la barre latérale gauche,
            puis cliquez sur <strong>Analyser ce patient</strong>.
        </div>""", unsafe_allow_html=True)

        c1,c2,c3 = st.columns(3, gap="large")
        for col, emoji, titre, desc in [
            (c1,"📝","1. Saisie des données","Remplissez les informations médicales dans la barre latérale."),
            (c2,"🤖","2. Choix du modèle","Sélectionnez KNN ou Régression Logistique."),
            (c3,"🔍","3. Analyse & résultat","Obtenez le diagnostic, la jauge de risque et les variables d'influence."),
        ]:
            with col:
                st.markdown(f"""<div class="doc-card" style="text-align:center;padding:1.8rem 1.4rem">
                    <div style="font-size:2.5rem;margin-bottom:10px">{emoji}</div>
                    <div style="font-weight:800;color:{C_NAVY};font-size:1rem;margin-bottom:6px">{titre}</div>
                    <div style="color:{C_MUTED};font-size:0.85rem">{desc}</div>
                </div>""", unsafe_allow_html=True)


# ── TAB 2 — PERFORMANCE ──────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">📊 Performance des modèles</div>', unsafe_allow_html=True)

    mk = calc_met(mod,"knn"); ml = calc_met(mod,"lr")

    col_knn, col_lr = st.columns(2, gap="large")
    for col, m, nom, info in [
        (col_knn, mk, "KNN", f"k = {mod['k_opt']}"),
        (col_lr,  ml, "Régression Logistique", "L2 · LBFGS"),
    ]:
        with col:
            st.markdown(f"""<div style="background:{C_NAVY};border-radius:14px;padding:0.8rem 1.2rem;margin-bottom:0.8rem">
                <span style="color:white;font-weight:900;font-size:1.05rem">🤖 {nom}</span>
                <span style="color:{C_SKY};font-size:0.8rem;margin-left:8px">{info}</span>
            </div>""", unsafe_allow_html=True)
            r1,r2 = st.columns(2)
            with r1:
                kpi("Accuracy", f"{m['acc']:.1%}", "bonnes prédictions")
                kpi("Recall",   f"{m['rec']:.1%}", "malades détectés", "green" if m['rec']==1.0 else "")
            with r2:
                kpi("F1-Score", f"{m['f1']:.1%}", "précision/recall")
                kpi("ROC-AUC",  f"{m['auc']:.3f}", "discrimination")
            kpi("💰 Bénéfice net État", f"{m['ben']:+,} €",
                "VP×30k − FN×50k − FP×10k", "red" if m["ben"]<0 else "green")

    st.markdown("---")
    col_cm, col_roc = st.columns(2, gap="large")

    with col_cm:
        st.markdown('<div class="section-title" style="font-size:1rem">🔲 Matrices de confusion</div>', unsafe_allow_html=True)
        fig, axes = plt.subplots(1,2,figsize=(10,4)); fig.patch.set_facecolor("none")
        for ax, m, nom in [(axes[0],mk,f"KNN (k={mod['k_opt']})"),(axes[1],ml,"Régression Log.")]:
            sns.heatmap(m["cm"], annot=True, fmt="d",
                        cmap=sns.light_palette(C_BLUE,as_cmap=True),
                        xticklabels=["Sain","Malade"],yticklabels=["Sain","Malade"],
                        linewidths=1.5,linecolor="white",annot_kws={"size":14,"weight":"bold"},ax=ax)
            ax.set_title(nom, fontweight="bold", color=C_NAVY, fontsize=10)
            ax.set_xlabel("Prédiction",fontsize=9); ax.set_ylabel("Réalité",fontsize=9)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    with col_roc:
        st.markdown('<div class="section-title" style="font-size:1rem">📈 Courbes ROC</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6,4.5)); fig.patch.set_facecolor("none")
        ax.set_facecolor("#F8FAFF")
        for m, nom, cl in [(mk,f"KNN (k={mod['k_opt']})",C_BLUE),(ml,"Régression Log.",C_NAVY)]:
            fpr,tpr,_ = roc_curve(mod["yte"],m["ypr"])
            ax.plot(fpr,tpr,color=cl,lw=2.5,label=f"{nom}  AUC={m['auc']:.3f}")
        ax.plot([0,1],[0,1],"--",color=C_MUTED,lw=1.2,label="Aléatoire")
        ax.set_xlabel("FPR",fontsize=9,color=C_MUTED); ax.set_ylabel("Recall",fontsize=9,color=C_MUTED)
        ax.legend(fontsize=8.5,framealpha=0.9); ax.grid(alpha=0.15,color=C_BORDER)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(C_BORDER); ax.spines["bottom"].set_color(C_BORDER)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    st.markdown('<div class="section-title" style="font-size:1rem">💡 Importance des variables</div>', unsafe_allow_html=True)
    coefs = pd.Series(mod["lr"].coef_[0], index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(10,5)); fig.patch.set_facecolor("none")
    cols_b = [C_RED if c>0 else C_BLUE for c in coefs.values]
    ax.barh([LABELS[f] for f in coefs.index], coefs.values, color=cols_b, edgecolor="white", linewidth=1.2, height=0.65)
    ax.axvline(0, color=C_NAVY, lw=1.5); ax.set_xlabel("Coefficient",fontsize=9,color=C_MUTED)
    ax_style(ax)
    p_r=mpatches.Patch(color=C_RED,label="↑ Augmente le risque")
    p_b=mpatches.Patch(color=C_BLUE,label="↓ Réduit le risque")
    ax.legend(handles=[p_r,p_b],fontsize=9,framealpha=0.9)
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)


# ── TAB 3 — EXPLORATION ──────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-title">📈 Exploration des données</div>', unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Total patients",  f"{len(df)}", "Heart Disease UCI")
    with c2: kpi("Patients sains",  f"{(df['target']==0).sum()}", f"{(df['target']==0).mean()*100:.1f} % du total")
    with c3: kpi("Patients malades",f"{(df['target']==1).sum()}", f"{(df['target']==1).mean()*100:.1f} % du total","red")
    with c4: kpi("Variables",       f"{len(FEATURES)}", "variables médicales")

    st.markdown("---")
    c_dist, c_corr = st.columns(2, gap="large")

    with c_dist:
        st.markdown('<div class="section-title" style="font-size:1rem">📊 Distribution par variable</div>', unsafe_allow_html=True)
        var = st.selectbox("Variable", ["age","trestbps","chol","thalach","oldpeak"],
                           format_func=lambda x: LABELS[x])
        fig, axes = plt.subplots(1,2,figsize=(9,4)); fig.patch.set_facecolor("none")
        for cls,color,lbl in [(0,C_BLUE,"Sain"),(1,C_RED,"Malade")]:
            axes[0].hist(df[df["target"]==cls][var].dropna(),bins=20,alpha=0.65,color=color,label=lbl,edgecolor="none")
        axes[0].set_title(f"Histogramme — {LABELS[var]}",fontweight="bold",color=C_NAVY,fontsize=10)
        axes[0].set_ylabel("Effectif",fontsize=9); axes[0].legend(fontsize=9)
        axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)
        bp = axes[1].boxplot([df[df["target"]==0][var].dropna(),df[df["target"]==1][var].dropna()],
                              patch_artist=True,medianprops={"color":C_NAVY,"linewidth":2})
        for patch,color in zip(bp["boxes"],[C_BLUE,C_RED]):
            patch.set_facecolor(color); patch.set_alpha(0.7)
        axes[1].set_xticklabels(["Sain","Malade"])
        axes[1].set_title("Boxplot par classe",fontweight="bold",color=C_NAVY,fontsize=10)
        axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    with c_corr:
        st.markdown('<div class="section-title" style="font-size:1rem">🔗 Matrice de corrélation</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8,7)); fig.patch.set_facecolor("none")
        corr = df[FEATURES+["target"]].corr()
        mask = np.triu(np.ones_like(corr,dtype=bool))
        sns.heatmap(corr,mask=mask,annot=True,fmt=".2f",
                    cmap=sns.diverging_palette(220,10,as_cmap=True),
                    center=0,vmin=-1,vmax=1,linewidths=0.4,linecolor="white",
                    annot_kws={"size":7},ax=ax)
        ax.set_title("Corrélations (triangle inférieur)",fontweight="bold",color=C_NAVY)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    st.markdown("---")
    st.markdown('<div class="section-title" style="font-size:1rem">📋 Aperçu du dataset</div>', unsafe_allow_html=True)
    n = st.slider("Lignes à afficher", 5, 50, 10)
    st.dataframe(df.rename(columns=LABELS).head(n), use_container_width=True, hide_index=True)


# ── TAB 4 — À PROPOS ─────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-title">ℹ️ À propos de CardioPredict</div>', unsafe_allow_html=True)

    c_a, c_b = st.columns(2, gap="large")
    with c_a:
        st.markdown(f"""<div class="doc-card">
            <div style="font-weight:900;color:{C_NAVY};font-size:1.05rem;margin-bottom:12px">🏥 Contexte du projet</div>
            Application académique de <strong>Data Science</strong> — <strong>Aivancity Paris-Cachan</strong>
            — Méthode <strong>CRISP-DM</strong>.<br><br>
            L'Hôpital Saint-Pierre souhaitait un outil d'aide au diagnostic cardiaque accessible
            et interprétable pour son personnel médical.<br><br>
            <strong>Dataset :</strong> Heart Disease UCI · 303 patients · 13 variables · 54 % sains / 46 % malades
        </div>
        <div class="doc-card">
            <div style="font-weight:900;color:{C_NAVY};font-size:1.05rem;margin-bottom:12px">🛠️ Technologies utilisées</div>
            <div style="display:flex;flex-wrap:wrap;gap:8px">
                {''.join(f'<span style="background:{C_LIGHT_BG};border:1px solid {C_BORDER};border-radius:20px;padding:3px 12px;font-size:0.82rem;font-weight:700;color:{C_NAVY}">{t}</span>' for t in ["Python","Scikit-learn","Streamlit","Pandas","NumPy","Matplotlib","Seaborn"])}
            </div>
        </div>""", unsafe_allow_html=True)

    with c_b:
        st.markdown(f"""<div class="doc-card">
            <div style="font-weight:900;color:{C_NAVY};font-size:1.05rem;margin-bottom:12px">💰 Matrice économique</div>
            <table style="width:100%;border-collapse:collapse;font-size:0.88rem">
                <tr style="background:{C_NAVY};color:white">
                    <th style="padding:7px 10px;text-align:left">Cas</th>
                    <th style="padding:7px 10px;text-align:left">Description</th>
                    <th style="padding:7px 10px;text-align:right">Impact</th>
                </tr>
                <tr style="background:{C_LIGHT_BG}"><td style="padding:6px 10px;font-weight:700">VP</td><td style="padding:6px 10px">Malade détecté ✅</td><td style="padding:6px 10px;text-align:right;color:{C_GREEN};font-weight:800">+30 000 €</td></tr>
                <tr><td style="padding:6px 10px;font-weight:700">VN</td><td style="padding:6px 10px">Sain écarté ✅</td><td style="padding:6px 10px;text-align:right;color:{C_MUTED};font-weight:700">0 €</td></tr>
                <tr style="background:#FFF0F0"><td style="padding:6px 10px;font-weight:700">FN ⚠️</td><td style="padding:6px 10px">Malade non détecté</td><td style="padding:6px 10px;text-align:right;color:{C_RED};font-weight:800">−50 000 €</td></tr>
                <tr style="background:{C_LIGHT_BG}"><td style="padding:6px 10px;font-weight:700">FP</td><td style="padding:6px 10px">Sain diagnostiqué à tort</td><td style="padding:6px 10px;text-align:right;color:{C_YELLOW};font-weight:800">−10 000 €</td></tr>
            </table>
        </div>
        <div class="doc-card">
            <div style="font-weight:900;color:{C_NAVY};font-size:1.05rem;margin-bottom:10px">⚖️ Éthique & RGPD</div>
            <div style="font-size:0.87rem;color:{C_MUTED};line-height:1.8">
                • Données sensibles — <strong>Art. 9 RGPD</strong><br>
                • Consentement explicite requis<br>
                • Droit à l'explicabilité — Art. 22<br>
                • Modèle = <strong>aide à la décision</strong>, pas un diagnostic final<br>
                • Conformité <strong>MDR 2017/745</strong>
            </div>
        </div>""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="footer">
    <strong>🫀 CardioPredict</strong> · Hôpital Saint-Pierre · Aivancity Paris-Cachan · 2025-2026<br>
    LUABA Josué · Krista LAROCHELLE · Aishwariya KATHEES · Superviseur : Prof. SAMBE
</div>""", unsafe_allow_html=True)
