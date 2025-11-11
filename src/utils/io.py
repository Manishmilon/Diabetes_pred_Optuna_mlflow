# src/utils/io.py

import os
import json
import pickle
import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV from disk."""
    return pd.read_csv(path)


def save_csv(df: pd.DataFrame, path: str) -> None:
    """Save a dataframe to CSV."""
    df.to_csv(path, index=False)


def load_json(path: str):
    """Load JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def save_json(obj, path: str) -> None:
    """Save Python object as JSON."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def save_pickle(obj, path: str) -> None:
    """Save object as pickle."""
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str):
    """Load pickle object."""
    with open(path, "rb") as f:
        return pickle.load(f)


def ensure_dir(path: str) -> None:
    """Create directory if missing."""
    os.makedirs(path, exist_ok=True)
