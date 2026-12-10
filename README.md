# Data-Driven Risk Stratification and Clinical Decision Support for HIV PrEP Eligibility Screening in Uganda

## 1. Project Description

This project implements an end-to-end statistical and machine learning pipeline—following the **CRISP-DM** lifecycle—to evaluate client eligibility for **HIV Pre-Exposure Prophylaxis (PrEP)** (`SR_35 Eligible for PrEP`) using multi-site clinical screening records in Uganda.

In high-volume HIV prevention clinics, manual paper-based screening is vulnerable to recording contradictions (such as clients marked sexually inactive in the past 6 months while reporting condomless intercourse), high rates of uncertain partner HIV histories (`"Dont Know"`), and inconsistent weighting of overlapping risk indicators. This project aligns with **UN Sustainable Development Goal 3 (Target 3.3)** and **Uganda's National Development Plan (NDP III / NDP IV)** Human Capital Development objectives by providing:

1. **Rigorous Data Preprocessing & EDA:** Automated validity checks, feature engineering (`STI_Symptom`, `Behavioral_Risk_Score`, `Age_Group`), and statistical hypothesis testing.
2. **Inferential Statistical Modelling:** A Cluster-Robust Multivariable Logistic Regression model (`AccessNos_Stat_model.pkl`) incorporating a theoretically motivated interaction term (`SR2_Sex_without_condom × Partner_unknown_HIV`).
3. **Machine Learning Triage & Streamlit Prototype:** Benchmarking penalized logistic regression, Random Forest, and Gradient Boosting with group-aware cross-validation, deploying the final selected **Tuned Random Forest pipeline (`AccessNos_recommended_model.pkl`)** inside an interactive **Streamlit** clinical decision-support application (`app.py`).

---

## 2. Data Sources & Collection Dates

* **Primary Dataset:** De-identified multi-site HIV PrEP clinical intake screening records (`N = 3,990` visit records across unique client identifiers; exported after cleaning as `AccessNos_clean.csv`).
* **Participating Health Facilities:** Multi-facility Ugandan clinics and community outreach sites encoded in the prefix of `Client Unique ID Generator` (including `TAS-ZO1H`, `TAS-TF5L`, `ZIA-ODL6`, `NSA-AFLG`, `WAK-UTCF`, `KAT-FMHE`, `NAB-AKPH`, `KIR-I2O4`, `NYE-THFQ`, `KIT-N9FX`, `KAS-A4SE`, `BUK-GLYS`, and `KIY-AJAG`).
* **Collection Period:** Routine facility intake records collected between **December 2024 and November 2026** (encoded in the `YY-MM` segments of `Client Unique ID Generator`, spanning `24-12` to `26-11`).
* **Unit of Analysis & Dependence Structure:** Individual client screening visit (`zone/client-visit` records). Because repeat visits exist for the same `Client Unique ID Generator`, all train/test splits (`GroupShuffleSplit`) and cross-validation folds (`StratifiedGroupKFold`) are strictly grouped by client ID to prevent entity leakage.

## Text Data

* **Source:** Biomedical literature metadata and abstracts were collected programmatically from **PubMed** via the **National Center for Biotechnology Information (NCBI) Entrez Programming Utilities (E-utilities) API** (`esearch` and `efetch` endpoints) using Python (`Biopython` / `Bio.Entrez`).
  * **Search Query:** `("PrEP" OR "pre-exposure prophylaxis") AND ("Uganda" OR "East Africa" OR "sub-Saharan")`
  * **Records Retrieved:** Top 300 results (sorted by relevance)
* **Licensing & Copyright:** As a U.S. federal agency, NCBI provides its database infrastructure and bibliographic citation metadata in the **public domain**, requesting attribution to the National Library of Medicine (NLM). However, **individual article abstracts remain protected by the copyright and licensing terms of their respective publishers or authors** (ranging from open-access Creative Commons licenses to standard publisher copyright). Anyone reusing or redistributing this dataset must comply with original copyright terms and applicable fair use guidelines.
* **Privacy:** This dataset contains only publicly indexed academic metadata (titles, abstracts, DOIs, journal details, and published author names). No private health records, patient data, or non-public personally identifiable information (PII) were accessed or stored. Data collection adhered strictly to [NCBI’s Usage Policies](https://nih.gov) and API rate limits.
* **Collection Date:** **December 8, 2026** *(Note: PubMed is indexed daily; exact record counts and relevance rankings reflect the database state at the time of collection).*

---

## 3. Software Environment & Reproducibility

* **Programming Language:** Python 3.10 or 3.11
* **Core Python Libraries:** `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `streamlit`, `jupyter`, `openpyxl`
* **Random Seeds (`random_state=42`):** Every stochastic operation in the pipeline is seeded with **`42`** for exact reproducibility:
  * **Group Train/Test Split (80/20):** `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)`
  * **Cross-Validation (5-Fold):** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
  * **Normality Sub-Sampling:** `.sample(min(5000, len(age_clean)), random_state=42)`
  * **ML Estimators & Hyperparameter Search:** `LogisticRegression(..., random_state=42)`, `RandomForestClassifier(..., random_state=42)`, `GradientBoostingClassifier(..., random_state=42)`, and `RandomizedSearchCV(..., random_state=42)`

---

## 4. Project Directory & Deliverables Structure

```text
project-folder/
├── data/
│   ├── B40077_B41098_raw.csv                           # De-identified PrEP screening dataset
│   └── B40077_B41098.csv                    # Cleaned & feature-engineered dataset
├── figures/
│   └── roc_pr_comparison.png                  # Generated diagnostic & evaluation plots
├── models/
│   ├── app.py                                 # Streamlit clinical decision-support prototype
│   ├── B40077_B41098_Stat_model.pkl               # Cluster-robust Logistic Regression model
│   ├── B40077_B41098_ML_model.pkl                 # Tuned Random Forest ML pipeline
│   └── B40077_B41098_recommended_model.pkl        # Final recommended model for deployment
├── B40077_B41098_analysis.ipynb       # End-to-end CRISP-DM Jupyter Notebook
├── requirements.txt                           # Python package dependencies
└── README.md                                  # Project documentation and setup guide
```

---

## 5. Setup and Installation Instructions

### Prerequisites

* **Python 3.10+** installed and accessible via your system terminal (`python` or `python3`).
* `pip` package manager installed.

### Step 1: Navigate to the Project Directory

Open your terminal (Command Prompt, PowerShell, or macOS/Linux Terminal) and move into the project folder:

```bash
cd path/to/project-folder
```

### Step 2: Create and Activate a Virtual Environment

Creating an isolated virtual environment prevents version conflicts with system-wide packages:

* **Windows (Command Prompt):**
  ```cmd
  python -m venv venv
  venv\Scripts\activate
  ```
* **Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
* **macOS / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### Step 3: Install Required Dependencies

With the virtual environment active, upgrade `pip` and install all dependencies listed in `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(If installing manually without `requirements.txt`, run: `pip install numpy pandas scipy statsmodels scikit-learn matplotlib seaborn joblib streamlit jupyter openpyxl`)*

---

## 6. How to Run the Notebook & Streamlit App

### A. Reproduce the Analysis & Generate Model Artifacts (`.pkl`)

1. Ensure the raw dataset CSV is placed in the project root directory.
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook B40077_B41098_analysis.ipynb
   ```
3. Click **Kernel > Restart & Run All** to execute all cells sequentially. This generates `B40077_B41098_analysis.csv`, `B40077_B41098_Stat_model.pkl`, `B40077_B41098_ML_model.pkl`, and `B40077_B41098_recommended_model.pkl`.

### B. Run the Streamlit Prototype (`app.py`)

1. Confirm that **`B40077_B41098_recommended_model.pkl`** is located in the same folder as **`app.py`**.
2. Execute the following command in your activated terminal:
   ```bash
   streamlit run app.py
   ```
3. Streamlit will start a local web server and automatically open your default browser at **`http://localhost:8501`**.
4. **Using the Prototype:**
   * **User Inputs:** Enter client demographics (`Age`, `Sex at birth`, `Population Category`), sexual/partner history (`SR1`, `SR2`, partner HIV status), and clinical symptoms/requests.
   * **Prediction Output:** Click **Evaluate PrEP Eligibility** to view the predicted eligibility classification, calibrated probability score, and priority tier (adjustable via the sidebar sensitivity threshold slider).
   * **Recommendation Panel:** Review the automated point-of-care clinical protocol (same-day rapid HIV test, baseline renal/Hepatitis B screening, counseling steps, or 72-hour PEP evaluation) and flagged risk triggers.
