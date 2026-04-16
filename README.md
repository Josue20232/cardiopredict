# 🫀 CardioPredict — Prédiction de Maladie Cardiaque

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?logo=pandas&logoColor=white)
![Methodology](https://img.shields.io/badge/Methodology-CRISP--DM-0D2B6B)
![License](https://img.shields.io/badge/License-MIT-green)

> Projet de Data Science appliqué à la médecine cardiaque, réalisé selon la méthodologie **CRISP-DM**.  
> Ce projet explore la prédiction de maladies cardiaques à partir de données cliniques réelles, en combinant analyse statistique rigoureuse, modélisation machine learning et déploiement d'une interface médicale interactive.

---

## 📋 Présentation

En explorant des datasets médicaux publics, j'ai voulu répondre à une question concrète :

> **"À partir des données cliniques d'un patient, est-il possible de prédire automatiquement la présence d'une maladie cardiaque ?"**

Ce projet suit la méthodologie **CRISP-DM** (Cross-Industry Standard Process for Data Mining) de bout en bout — de la compréhension métier jusqu'au déploiement d'une application web accessible au personnel médical.

### 🎯 Objectifs

- Analyser et explorer un dataset médical réel (UCI Heart Disease)
- Appliquer des **tests statistiques** pour valider la pertinence des variables
- Construire et comparer des modèles de **classification binaire** (KNN, Régression Logistique)
- Intégrer une **logique économique** (matrice coûts/bénéfices) dans l'évaluation des modèles
- Déployer une **application Streamlit** intuitive pour les médecins

---

## 🗂️ Structure du projet

```
cardiopredict/
│
├── 📓 notebook_CRISP_DM_HeartDisease.ipynb   # Analyse complète CRISP-DM
├── 🖥️  streamlit_app.py                       # Application web Streamlit
├── 📊 HeartDiseaseUCI.csv                     # Dataset UCI Heart Disease
├── 📦 requirements.txt                        # Dépendances Python
└── 📖 README.md                               # Documentation
```

---

## 📊 Dataset

**Source :** [UCI Machine Learning Repository — Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)

| Caractéristique | Valeur |
|---|---|
| Patients | 303 |
| Variables médicales | 13 |
| Patients sains | 164 (54,1 %) |
| Patients malades | 139 (45,9 %) |
| Valeurs manquantes | 6 (traitées par imputation médiane) |

### Variables principales

| Variable | Description | Type |
|---|---|---|
| `age` | Âge du patient | Continue |
| `sex` | Sexe (1=Homme, 0=Femme) | Catégorielle |
| `cp` | Type de douleur thoracique (1-4) | Catégorielle |
| `trestbps` | Pression artérielle au repos (mmHg) | Continue |
| `chol` | Taux de cholestérol (mg/dl) | Continue |
| `thalach` | Fréquence cardiaque maximale | Continue |
| `oldpeak` | Dépression ST induite par effort | Continue |
| `ca` | Nb de vaisseaux colorés (fluoroscopie) | Catégorielle |
| `target` | **Maladie cardiaque** (1=malade, 0=sain) | **Cible** |

---

## 🔬 Méthodologie CRISP-DM

### Étape 1 — Business Understanding
Définition de la problématique médicale et de la **matrice économique** :

| Cas | Description | Impact |
|---|---|---|
| Vrai Positif (VP) | Malade correctement détecté | **+30 000 €** |
| Vrai Négatif (VN) | Sain correctement écarté | 0 € |
| Faux Négatif (FN) ⚠️ | Malade non détecté | **−50 000 €** |
| Faux Positif (FP) | Sain diagnostiqué à tort | **−10 000 €** |

> **Formule :** `Bénéfice Net = VP×30 000 − FN×50 000 − FP×10 000`

### Étape 2 — Data Understanding
- Analyse exploratoire complète (distributions, outliers)
- **Tests statistiques :** ANOVA, Khi-deux (χ²), corrélation de Pearson point-bisériale
- Matrice de corrélation inter-variables

### Étape 3 — Data Preparation
- Imputation des valeurs manquantes par la **médiane** (SimpleImputer)
- Binarisation de la variable cible (`num ≥ 1 → malade`)
- Split **stratifié** 80/20 (train/test)
- Normalisation **StandardScaler** (fit sur train uniquement → évite le data leakage)

### Étape 4 — Modeling
- **KNN** : k optimal déterminé par cross-validation 5-folds (k=5 retenu)
- **Régression Logistique** : régularisation L2, solveur LBFGS

### Étape 5 — Evaluation
- Métriques : Accuracy, Precision, Recall, F1-score, ROC-AUC
- Matrices de confusion, courbes ROC comparées
- **Calcul des bénéfices nets** pour chaque modèle
- Explicabilité via les coefficients de la régression logistique

### Étape 6 — Deployment
Application Streamlit avec 4 onglets : Prédiction, Performance, Exploration, À propos.

---

## 📈 Résultats

| Métrique | KNN (k=5) | Régression Logistique |
|---|---|---|
| Accuracy | **88,5 %** | 86,9 % |
| Recall | **100,0 %** ✅ | 92,9 % |
| F1-Score | **88,9 %** | 86,7 % |
| ROC-AUC | 0,923 | **0,951** |
| Faux Négatifs | **0** ✅ | 2 |
| Bénéfice net | **+770 000 €** ✅ | +620 000 € |

### 🏆 Modèle retenu : KNN (k=5)

Le KNN a été retenu pour deux raisons principales :
1. **Recall = 100 %** — aucun patient malade n'est passé inaperçu sur l'ensemble de test
2. **Bénéfice net maximal** — +770 000 € vs +620 000 € pour la régression logistique

> ⚠️ La régression logistique offre un meilleur ROC-AUC (0,951), mais ses 2 faux négatifs représentent un risque médical et économique inacceptable dans ce contexte.

---

## 🖥️ Application Streamlit

L'application propose une interface professionnelle thème **bleu hospitalier** avec 4 onglets :

| Onglet | Contenu |
|---|---|
| 🔍 Prédiction Patient | Saisie des données, diagnostic, jauge de risque, variables influentes |
| 📊 Performance | Métriques comparatives, matrices de confusion, courbes ROC |
| 📈 Exploration | Distributions, boxplots, matrice de corrélation |
| ℹ️ À propos | Contexte, matrice économique, éthique & RGPD |

---

## 🚀 Installation & Lancement

### Prérequis
- Python 3.10+
- Anaconda (recommandé)

### 1. Cloner le dépôt

```bash
git clone https://github.com/Josue20232/cardiopredict.git
cd cardiopredict
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. Lancer le notebook (analyse complète)

```bash
jupyter notebook notebook_CRISP_DM_HeartDisease.ipynb
```

> Exécuter toutes les cellules dans l'ordre (**Cell → Run All**).  
> Les fichiers `.pkl` (modèles sauvegardés) sont générés automatiquement.

### 4. Lancer l'application Streamlit

```bash
streamlit run streamlit_app.py
```

Ouvrir [http://localhost:8501](http://localhost:8501) dans le navigateur.

---

## 🧪 Dépendances

```
streamlit>=1.32.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
yellowbrick>=1.5
```

---

## ⚖️ Considérations éthiques & RGPD

Ce projet soulève des questions importantes sur l'utilisation des données médicales :

- 📋 **Art. 9 RGPD** — Les données médicales sont des données sensibles nécessitant un consentement explicite
- 🔍 **Art. 22 RGPD** — Droit à l'explication pour toute décision algorithmique
- ⚖️ **MDR 2017/745** — Conformité à la directive européenne sur les dispositifs médicaux IA
- 🎯 **Usage** — Ce modèle est une **aide à la décision**, pas un diagnostic médical final
- 👥 **Biais** — Dataset composé à 68 % d'hommes, performance à auditer par sous-groupes

---

## 🔮 Perspectives d'amélioration

- [ ] Tester des algorithmes plus puissants : Random Forest, XGBoost, SVM
- [ ] Optimisation des hyperparamètres par GridSearchCV
- [ ] Intégrer une analyse SHAP pour l'explicabilité patient
- [ ] Déploiement cloud (Streamlit Community Cloud / AWS)
- [ ] Validation sur un dataset interne hospitalier
- [ ] Interface multilingue (français / anglais)

---

## 📁 Détails techniques

### Choix techniques expliqués

**Pourquoi SimpleImputer plutôt que suppression des lignes ?**  
Avec seulement 303 patients, supprimer 6 lignes aurait réduit significativement le dataset. L'imputation par médiane est robuste aux valeurs aberrantes et préserve la taille des données.

**Pourquoi un split stratifié ?**  
Le dataset est relativement équilibré (54/46), mais la stratification garantit que cette proportion est rigoureusement respectée dans train et test, évitant tout biais d'échantillonnage.

**Pourquoi StandardScaler fit uniquement sur le train ?**  
Fitter le scaler sur l'ensemble complet avant le split constituerait un *data leakage* — le modèle aurait indirectement "vu" les données de test lors de l'entraînement, biaisant les métriques d'évaluation.

**Pourquoi le recall est-il prioritaire sur l'accuracy ?**  
Dans un contexte médical, un faux négatif (patient malade non détecté) est bien plus grave qu'un faux positif. Le recall mesure directement la capacité à identifier tous les patients malades.

---

## 📚 Références

- [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [Méthodologie CRISP-DM](https://www.datascience-pm.com/crisp-dm-2/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- RGPD — [Règlement (UE) 2016/679](https://eur-lex.europa.eu/legal-content/FR/TXT/?uri=CELEX:32016R0679)
- MDR — [Règlement (UE) 2017/745](https://eur-lex.europa.eu/legal-content/FR/TXT/?uri=CELEX:32017R0745)

---

## 👤 Auteur

**LUABA Josué**  
Master 2 Data Management — IA & Data Governance  
Aivancity Paris-Cachan | 2025-2026  

[![GitHub](https://img.shields.io/badge/GitHub-Josue20232-181717?logo=github)](https://github.com/Josue20232)

---

*Projet réalisé dans le cadre du cours Fondements du Machine Learning — Aivancity Paris-Cachan*
