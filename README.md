# Project SeniorCare — Full GOTOV Prototype (Members 1–4)

An accessible, caregiver-friendly **Streamlit** website for **Project SeniorCare**, built on the **GOTOV** older-adult wearable sensor dataset (31 participants with COSMED data, 14,491 five-second windows, strict **24 train / 7 unseen test** split).

> **Important Safety Notice:** This is an educational and research prototype only. It is **not a medical diagnosis tool**, does **not detect falls or emergencies**, and must **never replace human caregivers, doctors, or emergency services**.

---

## All Four Project Components

| Member | Component | Script | Model / Output | Headline Test Result (7 unseen adults) |
|---|---|---|---|---|
| **Member 1** | Preprocessing & Energy Expenditure Regression | `src/preprocess.py`, `src/predict.py` | `models/regressor.joblib`, `outputs/regression.csv` | Random Forest: **Test MAE 0.9827 kcal/min**, **R² 0.6853** |
| **Member 2** | Activity Group Classification (6 everyday groups) | `src/classify.py` | `models/classifier.joblib`, `outputs/classification.csv` | Random Forest: **Test Macro F1 0.8357**, **Acc 87.6%** |
| **Member 3** | Unsupervised Activity Clustering | `src/cluster.py` | `models/clusterer.joblib`, `outputs/clusters.csv` | PCA (9 comp, 91.6%) + K-Means (`k = 2`): **Test silhouette 0.3649** |
| **Member 4** | Accessible Caregiver Website | `app.py`, `views/*.py`, `utils/*.py` | 7-page Streamlit app | Live input for all 3 models + clearly labeled simulated days |

---

## Folder Structure

```text
SeniorCare_GOTOV/
├── .streamlit/config.toml        # High-contrast, accessible light theme
├── app.py                        # Main Streamlit entry point (7-page navigation)
├── utils/
│   ├── data_loader.py            # Safe cached loaders + missing-file & schema checks
│   ├── simulation.py             # Deterministic 14-day SIMULATED history builder
│   └── styles.py                 # High-contrast CSS, phone layout & plain labels
├── views/
│   ├── home.py                   # 1. Home: problem, who it helps, how it works
│   ├── overview.py               # 2. Overview: test participants, activities, energy
│   ├── participant.py            # 3. Participant: timeline (M2), energy (M1), clusters (M3)
│   ├── review_flags.py           # 4. Review flags: clearly labeled SIMULATED days
│   ├── predict_demo.py           # 5. Try it: real window, sliders & CSV -> ALL 3 outputs
│   ├── model_results.py          # 6. Model results: tabs for Members 1, 2, and 3
│   └── limitations.py            # 7. Limitations: safety limits + file audit check
├── data/
│   ├── features.csv              # 14,491 windows, 31 subjects, 32 f_ features
│   ├── test_subjects.csv         # 7 held-out test subjects (seed 42)
│   └── GOTOV_DataSummary.csv     # Optional public GOTOV age/sex/weight summary
├── models/
│   ├── regressor.joblib          # Member 1 Random Forest (~26 MB)
│   ├── classifier.joblib         # Member 2 Random Forest (~23 MB)
│   └── clusterer.joblib          # Member 3 Scaler + PCA + K-Means (~54 KB)
├── outputs/
│   ├── regression.csv            # Member 1 test predictions (3,079 rows)
│   ├── classification.csv        # Member 2 test predictions & probs (3,060 rows)
│   └── clusters.csv              # Member 3 assignments & 2D PCA coords (14,491 rows)
├── src/
│   ├── preprocess.py             # Member 1 preprocessing (unchanged)
│   ├── predict.py                # Member 1 regression training/CV (unchanged)
│   ├── classify.py               # Member 2 6-group activity classifier (GroupKFold CV)
│   └── cluster.py                # Member 3 unsupervised PCA + K-Means clustering
└── requirements.txt
```

---

## Verified Model Results (Strict Subject-Level Split)

Split: **24 training adults** / **7 unseen held-out test adults** (`GOTOV07`, `GOTOV17`, `GOTOV23`, `GOTOV26`, `GOTOV31`, `GOTOV34`, `GOTOV36`, seed 42).

### Member 1 — Energy Expenditure (`energy_target`, kcal/min)
| Model | CV OOF MAE | CV OOF R² | Test MAE | Test R² |
|---|---:|---:|---:|---:|
| Mean baseline (`DummyRegressor`) | 2.0322 | -0.0071 | 2.0961 | -0.0129 |
| Ridge (`StandardScaler + Ridge`) | 1.0017 | 0.7142 | 1.1497 | 0.6154 |
| **Random Forest** *(selected by CV)* | **0.9446** | **0.7170** | **0.9827** | **0.6853** |

### Member 2 — Activity Group Classification (6 everyday groups, `syncJumping` excluded)
| Model | CV OOF Macro F1 | CV Acc | Test Macro F1 | Test Acc | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline (`DummyClassifier`) | 0.0825 | 20.7% | 0.0642 | 23.9% | 0.0919 |
| Logistic Regression (`StandardScaler`) | 0.7352 | 76.6% | 0.7946 | 81.9% | 0.8340 |
| **Random Forest** *(selected by CV)* | **0.7788** | **81.9%** | **0.8357** | **87.6%** | **0.8846** |
| HistGradientBoosting | 0.7675 | 81.1% | 0.8246 | 86.8% | 0.8757 |

### Member 3 — Unsupervised Activity Clustering (no labels / no energy used in fit)
- PCA retained **9 components** explaining **91.6%** of training feature variance.
- Selected **`k = 2`** by highest training Silhouette Score (**0.3657** train, **0.3649** held-out test).
- **Cluster 0:** *Mostly sitting & household (light)* — avg `3.17 kcal/min` (train `n = 7,779`)
- **Cluster 1:** *Mostly walking & exercise (higher effort)* — avg `6.17 kcal/min` (train `n = 3,633`)

---

## Run Locally (Windows PowerShell)

```powershell
cd "C:\Users\haris\.gemini\antigravity\scratch\SeniorCare_GOTOV"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# (Optional — only if rebuilding Member 2 / Member 3 outputs)
python src/classify.py
python src/cluster.py

# Launch the Streamlit website
streamlit run app.py
```

---

## Deploy to Streamlit Community Cloud

1. Push `SeniorCare_GOTOV` to GitHub (keep `data/raw/` ignored in `.gitignore`).
   - File sizes: `regressor.joblib` (~26 MB), `classifier.joblib` (~23 MB), `clusterer.joblib` (~54 KB), `features.csv` (~7.8 MB), `clusters.csv` (~2.1 MB) — all fit under GitHub's 100 MB per-file limit.
2. Open [https://share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Pick your repository, branch `main`, main file **`app.py`**.
4. In **Advanced settings**, choose **Python 3.10** or **3.11** (matching `scikit-learn==1.7.2` in `requirements.txt`).
5. Click **Deploy!**

---

## Citation

- Paraschiakos, S., Cachucho, R., Moed, M. et al. *Activity recognition using wearable sensors for tracking the elderly.* User Model User-Adap Inter (2020). https://doi.org/10.1007/s11257-020-09268-2
- Paraschiakos, S. et al. *RNNs on monitoring physical activity energy expenditure in older people* (2020). https://arxiv.org/abs/2006.01169
