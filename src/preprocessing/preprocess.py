# src/preprocessing/preprocess.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from pathlib import Path
from src.utils.io import save_csv

def build_preprocessing_pipeline(num_cols, cat_cols):
    """
    Returns a ColumnTransformer that handles:
    - numeric imputation + scaling
    - categorical imputation + one-hot encoding
    """

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])

    return preprocessor


def preprocess_and_save(df: pd.DataFrame, target_col: str):
    """
    Splits data → saves train.csv and test.csv in data/processed/
    """

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    Path("data/processed").mkdir(parents=True, exist_ok=True)

    save_csv(train_df, "data/processed/train.csv")
    save_csv(test_df, "data/processed/test.csv")

    return X_train.columns.tolist()
