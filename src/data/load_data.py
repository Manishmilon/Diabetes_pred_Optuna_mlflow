from pathlib import Path
import pandas as pd
from src.utils.io import load_csv

DATA_DIR = Path("data")


def load_raw_data(filename: str) -> pd.DataFrame:
    path = DATA_DIR / "raw" / filename
    return load_csv(path)


def load_processed_data(train_file: str, test_file: str, target_col: str):
    train_path = DATA_DIR / "processed" / train_file
    test_path = DATA_DIR / "processed" / test_file

    train_df = load_csv(train_path)
    test_df = load_csv(test_path)

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]

    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    return X_train, y_train, X_test, y_test


# ✅ ADD THIS
def get_column_types(df, target_col):
    """
    Automatically detect numerical and categorical columns.
    Excludes the target column.
    """
    num_cols = df.drop(columns=[target_col]).select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df.drop(columns=[target_col]).select_dtypes(include=["object", "category"]).columns.tolist()
    return num_cols, cat_cols
