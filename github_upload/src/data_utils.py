"""Shared helpers for loading the UCI student dropout dataset.

Every notebook imports from here, so the data is loaded, renamed and split
the same way each time. That keeps the project reproducible.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# One seed for every random process (split, CV shuffling, models).
RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

ORIGINAL_TARGET = "Target"          # Dropout / Enrolled / Graduate
BINARY_TARGET = "dropout"           # 1 = Dropout, 0 = Enrolled or Graduate

# ---------------------------------------------------------------------------
# Feature groups (after clean_column_names)
# ---------------------------------------------------------------------------
# Nominal categories stored as integer codes. The numbers are labels, not
# quantities (e.g. Course 9991 is not "bigger" than Course 33), so they are
# one-hot encoded.
NOMINAL_COLS = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nationality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]

# Already 0/1 indicators: they need no encoding.
BINARY_COLS = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]

SECOND_SEM_COLS = [
    "Curricular units 2nd sem (credited)", "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)",
]


def numeric_cols(columns):
    """Every column that is neither nominal nor binary is treated as numeric
    (counts, grades, age, macro-economic rates, application order)."""
    return [c for c in columns if c not in NOMINAL_COLS + BINARY_COLS]


def early_warning_features(X: pd.DataFrame) -> pd.DataFrame:
    """Main feature set: information available by the END OF THE 1ST SEMESTER.
    The 2nd-semester columns are removed, because they would not exist when a
    mid-year early-warning prediction is made."""
    return X.drop(columns=SECOND_SEM_COLS)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Remove stray whitespace (one header contains a tab character) and
    fix the source spelling 'Nacionality'. No values are changed."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df.rename(columns={"Nacionality": "Nationality"})


def load_raw() -> pd.DataFrame:
    """Load the raw CSV exactly as downloaded (semicolon-separated, UTF-8 with BOM)."""
    df = pd.read_csv(RAW_DATA_PATH, sep=";", encoding="utf-8-sig")
    return clean_column_names(df)


def add_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create the binary target: 1 if the student dropped out, otherwise 0."""
    df = df.copy()
    df[BINARY_TARGET] = (df[ORIGINAL_TARGET] == "Dropout").astype(int)
    return df


def get_X_y(df: pd.DataFrame):
    """Separate the features (X) from the target (y). Both target columns are
    removed from X, because the original 3-class label would leak the answer."""
    X = df.drop(columns=[ORIGINAL_TARGET, BINARY_TARGET])
    y = df[BINARY_TARGET]
    return X, y


def split_data(X, y, test_size=0.2):
    """Stratified 80/20 split. The test set is locked until the final evaluation."""
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
