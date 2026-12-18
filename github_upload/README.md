# Predicting Student Dropout in Higher Education (CMP6202 Coursework)

CMP6202 Artificial Intelligence and Machine Learning, individual coursework, Birmingham City University, 2026–27.

## Research question
Can we predict whether a student will **drop out**, using enrolment, demographic, socio-economic and first-year academic data, so that a university can target support early?

- **Task:** supervised binary classification
- **Target:** `dropout` (1 = Dropout, 0 = Enrolled or Graduate), derived from the dataset's original 3-class `Target` column
- **Positive class:** Dropout. A missed at-risk student (false negative) is the costliest error, so recall is monitored closely.

## Dataset
| Item | Detail |
|------|--------|
| Name | Predict Students' Dropout and Academic Success |
| Creators | V. Realinho, M. Vieira Martins, J. Machado, L. Baptista (Instituto Politécnico de Portalegre) |
| Source | UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success |
| DOI | https://doi.org/10.24432/C5MC89 |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0). Sharing and adaptation are allowed for any purpose, including academic use, provided credit is given. |
| Accessed | 17 December 2026 |
| Size | 4,424 rows, 36 features + 1 target |
| File | `data/raw/data.csv` (semicolon-separated, unchanged from the source) |

The raw file is included unchanged, which CC BY 4.0 permits, with attribution as above.

## Repository structure
```
data/raw/          original dataset (unchanged)
data/processed/    (reserved; preprocessing happens inside sklearn Pipelines, so no processed copy is needed)
notebooks/         analysis notebooks, run in numerical order
src/               shared Python code (data loading, split, constants)
figures/           plots saved by the notebooks (used in the report)
results/           metric tables saved by the notebooks
requirements.txt   pinned library versions
```

## How to run
Tested with Python 3.14 on Windows 11.

```bash
git clone <this-repo-url>
cd <repo-folder>
python -m venv .venv
# Windows:   .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```
Then open and run the notebooks in `notebooks/` in numerical order (Kernel → Restart & Run All).
All random processes use `random_state=42`, so the results are reproducible.

## Notebooks
| Notebook | Purpose |
|----------|---------|
| `01_inspection_split_eda.ipynb` | Data inspection, stratified train/test split, EDA on the training set only |
| `02_modelling.ipynb` | Baseline, Logistic Regression and Random Forest pipelines, cross-validation, tuning, final test evaluation |

## Methodology (summary)
1. Structural checks on the full dataset (shape, types, missing values, duplicates). These are row-level checks only, with nothing learned from the data.
2. Stratified 80/20 train/test split. The test set is locked until the final evaluation.
3. EDA on the training set only.
4. All preprocessing (one-hot encoding, scaling) is inside scikit-learn `Pipeline`/`ColumnTransformer` objects, so it is re-fitted within every cross-validation fold. This prevents data leakage.
5. Dummy baseline, then Logistic Regression and Random Forest, compared with stratified 5-fold cross-validation on the same folds and metrics.
6. Hyperparameter tuning with `GridSearchCV` on the training set.
7. A single final evaluation on the held-out test set.

## Licence and attribution
Dataset © the creators listed above, used under CC BY 4.0. Code written for academic coursework.
